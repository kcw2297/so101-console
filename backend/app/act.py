"""ACT 체크포인트를 제어 루프에서 쓰기 위한 쪽. 계산은 act_worker 프로세스가 한다."""

import json
import socket
import subprocess
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from .cameras import Cameras
from .joints import JOINTS, NAMES
from .policy import check_start
from .robot import RobotDriver

BACKEND = Path(__file__).resolve().parent.parent
LOWER = np.array([j.lower for j in JOINTS], np.float32)
UPPER = np.array([j.upper for j in JOINTS], np.float32)
LOAD_SEC = 180.0
REPLAN = 0.5  # 묶음의 이만큼을 쓰면 지금 화면을 보고 다시 예측한다
LATE_SEC = 1.0


class ActPolicy:
    def __init__(self, path: Path, cameras: Cameras) -> None:
        self.cameras = cameras
        self.fps: int = json.loads((path.parent / "config.json").read_text())["fps"]
        ours, theirs = socket.socketpair()
        with theirs:
            self.process = subprocess.Popen([sys.executable, "-m", "app.act_worker", str(path), str(theirs.fileno())],
                                            cwd=BACKEND, pass_fds=[theirs.fileno()])
        self.pipe = Connection(ours.detach())
        try:
            if not self.pipe.poll(LOAD_SEC):
                raise ValueError("모델을 여는 데 너무 오래 걸려요.")
            info = self._receive()
            if missing := set(info["cameras"]) - set(cameras.names):
                raise ValueError(f"이 모델은 카메라가 더 필요해요: {', '.join(sorted(missing))}")
            self.names: list[str] = info["cameras"]
        except Exception:
            self.close()
            raise

    def _receive(self) -> dict:
        try:
            out = self.pipe.recv()
        except (EOFError, OSError) as e:
            raise ValueError("추론 프로세스가 멈췄어요.") from e
        if "error" in out:
            raise ValueError(f"모델 계산에 실패했어요: {out['error']}")
        return out

    def request(self, state: list[float]) -> None:
        shots = {n: self.cameras.latest(n) for n in self.names}
        if not all(shots.values()):
            raise ValueError("카메라 화면이 끊겨 멈췄어요.")
        try:
            self.pipe.send((state, shots))
        except OSError as e:
            raise ValueError("추론 프로세스가 멈췄어요.") from e

    def result(self) -> tuple[np.ndarray, float] | None:
        """계산이 끝났으면 (동작 묶음, 걸린 ms). 기다리지 않는다."""
        if not self.pipe.poll(0):
            return None
        out = self._receive()
        if not np.isfinite(out["actions"]).all():
            raise ValueError("모델이 올바르지 않은 값을 냈어요.")
        return np.clip(out["actions"], LOWER, UPPER), out["ms"]

    def player(self) -> "ActPlayer":
        return ActPlayer(self)

    def close(self) -> None:
        self.pipe.close()  # 입력이 끊기면 스스로 끝난다
        self.process.terminate()


class ActPlayer:
    """묶음을 쓰는 동안 다음 묶음을 미리 계산해, 추론을 기다리느라 로봇이 멈칫하지 않게 한다."""

    def __init__(self, policy: ActPolicy) -> None:
        self.policy = policy
        self.queue: list[np.ndarray] = []
        self.size = 0
        self.acc = 1.0
        self.asked: float | None = None  # 계산을 맡긴 시각
        self.waited = 0  # 맡긴 뒤 지나간 프레임 수
        self.started = False
        self.ms: float | None = None

    def tick(self, driver: RobotDriver, dt: float) -> None:
        self.acc += dt * self.policy.fps
        while self.acc >= 1.0:
            self.acc -= 1.0
            self._frame(driver)

    def _frame(self, driver: RobotDriver) -> None:
        if self.asked is not None:
            self.waited += 1
            if got := self.policy.result():
                actions, self.ms = got
                # 묶음은 맡긴 순간부터의 동작이다. 계산하는 사이에 지나간 만큼은 버린다.
                late = self.waited if self.started else 0
                self.queue, self.size, self.asked = list(actions[late:]), len(actions), None
                if not self.started and self.queue:
                    check_start(driver, dict(zip(NAMES, map(float, self.queue[0]), strict=True)))
                    self.started = True
        if self.asked is None and len(self.queue) <= self.size * (1 - REPLAN):
            pos = driver.read_position()
            self.policy.request([pos[n] for n in NAMES])
            self.asked, self.waited = time.monotonic(), 0
        if self.queue:
            driver.set_target(dict(zip(NAMES, map(float, self.queue.pop(0)), strict=True)), fast=True)
        elif time.monotonic() - self.asked > LATE_SEC + (4 if not self.started else 0):
            raise ValueError("추론이 로봇을 따라오지 못해 멈췄어요.")
