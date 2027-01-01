"""작은 모방 학습 모델. 최근 관절 상태를 보고 다음 1초 동안의 목표 자세를 한 번에 예측한다.

한 프레임씩이 아니라 묶음(action chunk)으로 예측하는 것은 ACT와 같은 생각이다. 멈춰 있는
구간에서 "계속 멈춰 있기"만 배우는 문제가 줄어든다. 카메라 영상은 쓰지 않으므로 물건의
위치가 바뀌면 따라가지 못한다. 구조를 배우기 위한 모델이지 ACT나 VLA를 대신하지 않는다.
"""

import json
from pathlib import Path

import numpy as np

from .joints import BY_NAME, JOINTS, NAMES
from .robot import RobotDriver

LOWER = np.array([j.lower for j in JOINTS], dtype=np.float32)
UPPER = np.array([j.upper for j in JOINTS], dtype=np.float32)
HISTORY_SEC = (0.0, 0.1, 0.3, 0.6, 1.2)  # 지난 상태를 함께 보면 같은 자세에서도 어디서 오던 길인지 구별된다
HIDDEN = 192
MAX_START_DIFF = 30.0


def offsets(fps: int) -> list[int]:
    return [round(s * fps) for s in HISTORY_SEC]


def normalize(x: np.ndarray) -> np.ndarray:
    return (x - LOWER) / (UPPER - LOWER) * 2 - 1


def denormalize(x: np.ndarray) -> np.ndarray:
    return (x + 1) / 2 * (UPPER - LOWER) + LOWER


class Mlp:
    """은닉층 두 개짜리 신경망. 순전파와 역전파를 직접 적어 두어 학습 과정이 그대로 보인다."""

    def __init__(self, params: dict[str, np.ndarray]) -> None:
        self.p = params

    @classmethod
    def new(cls, n_in: int, n_out: int, rng: np.random.Generator) -> "Mlp":
        sizes = [n_in, HIDDEN, HIDDEN, n_out]
        p = {}
        for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
            scale = np.sqrt(2 / a) if i < 2 else 0.01
            p[f"w{i}"] = (rng.normal(size=(a, b)) * scale).astype(np.float32)
            p[f"b{i}"] = np.zeros(b, dtype=np.float32)
        return cls(p)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        h1 = np.maximum(0, x @ self.p["w0"] + self.p["b0"])
        h2 = np.maximum(0, h1 @ self.p["w1"] + self.p["b1"])
        return h2 @ self.p["w2"] + self.p["b2"], [x, h1, h2]

    def gradients(self, cache: list[np.ndarray], d_out: np.ndarray) -> dict[str, np.ndarray]:
        x, h1, h2 = cache
        d2 = (d_out @ self.p["w2"].T) * (h2 > 0)
        d1 = (d2 @ self.p["w1"].T) * (h1 > 0)
        return {"w2": h2.T @ d_out, "b2": d_out.sum(0), "w1": h1.T @ d2, "b1": d2.sum(0),
                "w0": x.T @ d1, "b0": d1.sum(0)}


class Policy:
    """체크포인트를 읽어 다음 동작을 예측한다."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as f:  # pickle을 막아 파일이 코드를 실행하지 못하게
            meta = json.loads(str(f["meta"]))
            params = {k: f[k] for k in f.files if k != "meta"}
        if meta["joints"] != NAMES:
            raise ValueError("이 체크포인트는 다른 관절 구성으로 학습했어요.")
        self.fps: int = meta["fps"]
        self.chunk: int = meta["chunk"]
        self.net = Mlp(params)
        self.history = offsets(self.fps)

    def predict(self, states: list[list[float]]) -> np.ndarray:
        """states는 fps 간격의 과거 상태(마지막이 지금). (chunk, 관절) 크기의 목표를 돌려준다."""
        last = len(states) - 1
        rows = normalize(np.array([states[max(0, last - o)] for o in self.history], dtype=np.float32))
        out, _ = self.net.forward(rows.reshape(1, -1))
        out = out.reshape(self.chunk, len(NAMES))
        if not np.isfinite(out).all():
            raise ValueError("모델이 올바르지 않은 값을 냈어요.")
        return np.clip(denormalize(out), LOWER, UPPER)

    def player(self) -> "PolicyPlayer":
        return PolicyPlayer(self)

    def close(self) -> None: ...


def check_start(driver: RobotDriver, first: dict[str, float]) -> None:
    """시연과 동떨어진 자세에서 실행하면 팔이 엉뚱한 길로 크게 움직인다."""
    if not driver.needs_power:
        return
    pos = driver.read_position()
    far = [BY_NAME[n].label for n, v in first.items() if n != "gripper" and abs(v - pos[n]) > MAX_START_DIFF]
    if far:
        raise ValueError(f"모델이 시작하려는 자세와 지금 자세가 많이 달라요 ({', '.join(far)}). 시연을 시작하던 자세로 옮겨 주세요.")


class PolicyPlayer:
    """제어 루프 안에서 모델을 돌린다. 묶음 하나를 다 쓰면 그때의 상태를 보고 다시 예측한다."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.states: list[list[float]] = []
        self.queue: list[np.ndarray] = []
        self.acc = 1.0
        self.started = False

    def tick(self, driver: RobotDriver, dt: float) -> None:
        self.acc += dt * self.policy.fps
        while self.acc >= 1.0:  # 루프가 잠깐 늦어도 기록한 fps의 시간 축을 지킨다
            self.acc -= 1.0
            pos = driver.read_position()
            self.states = [*self.states, [pos[n] for n in NAMES]][-(self.policy.history[-1] + 1):]
            if not self.queue:
                self.queue = list(self.policy.predict(self.states))
                if not self.started:
                    check_start(driver, dict(zip(NAMES, map(float, self.queue[0]), strict=True)))
                    self.started = True
            driver.set_target(dict(zip(NAMES, map(float, self.queue.pop(0)), strict=True)), fast=True)


def save_checkpoint(path: Path, net: Mlp, fps: int, chunk: int) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=json.dumps({"joints": NAMES, "fps": fps, "chunk": chunk}), **net.p)
    tmp.replace(path)
