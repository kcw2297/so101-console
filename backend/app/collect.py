"""시연을 사람 손 없이 모은다. 휴지를 찾고, 사람의 시연을 그 자리로 옮겨 실행하고, 성공했는지 판정한다.

모델을 실행할 때도 같은 틀로 기록하고 판정한다. 그래서 잘된 실행은 그대로 다음 학습의 데이터가 된다.
물건을 제자리로 돌려놓는 일과 다음 한 번을 시작하는 일은 사람이 한다.
"""

from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Protocol

import numpy as np

from .act import ActPolicy
from .cameras import Cameras
from .joints import NAMES
from .kinematics import tool
from .robot import RobotDriver
from .runtime import Recording
from .storage import read_episode, read_image
from .tasks import Task, TaskFailed
from .warp import Demo, TooFar, moments, nearest

AUTO, TRIAL = "자동 시연", "모델 실행"  # 스스로 기록한 에피소드에 붙이는 태그
LOOKS = 8  # 휴지 위치는 여러 번 보고 가운데 값을 쓴다
SPREAD = 0.025  # 볼 때마다 이보다 크게 달라지면 믿지 않는다 (m)
CHECK_SEC = 0.15
CARRY_SEC = 0.7  # 이만큼은 계속 들고 있어야 집은 것으로 본다
NEAR_BOX = 0.07  # 시연에서 놓던 자리와 이만큼 가까우면 상자 위로 본다


class Eyes(Protocol):
    """손목 카메라 화면을 읽는 쪽 (vision.py)."""

    def locate(self, jpeg: bytes, q: np.ndarray) -> np.ndarray | None: ...
    def locate_box(self, jpeg: bytes, q: np.ndarray) -> np.ndarray | None: ...
    def held(self, jpeg: bytes) -> bool: ...


def _first_look(path: Path, state: np.ndarray, look) -> np.ndarray | None:
    """시연 첫 화면들에서 본 자리. 실행할 때와 같은 자세, 같은 방법으로 본다."""
    seen = [at for i in range(LOOKS) if (at := look(read_image(path, "wrist", i), state[i])) is not None]
    return np.median(seen, axis=0) if len(seen) >= LOOKS / 2 else None


def load_demos(paths: list[Path], fps: int, eyes: Eyes) -> list[Demo]:
    """본보기로 쓸 수 있는 시연만 고른다. 한 번에 집지 못하고 다시 집은 시연은 뺀다."""
    out = []
    for path in paths:
        e = read_episode(path)
        state, action = np.array(e["state"], float), np.array(e["action"], float)
        try:
            grasp, release = moments(action[:, 5], fps)
        except ValueError:
            continue
        # 집기 전에 그리퍼는 한 번만 벌어졌다 닫혀야 한다.
        before = action[: grasp + 1, 5]
        open_at = int(before.argmax())
        level = before.max() / 2
        if (before[: open_at] > level).any() and (np.diff((before > level).astype(int)) == 1).sum() > 1:
            continue
        spot, box = (_first_look(path, state, look) for look in (eyes.locate, eyes.locate_box))
        if spot is None:
            continue
        # 닫으라고 한 뒤 손가락이 실제로 다 닫히기까지 조금 걸린다.
        out.append(Demo(path, fps, state, action, min(grasp + int(0.2 * fps), release - 1), release, spot, box))
    return out


class Judge:
    """들고 있던 구간과 놓은 자리로 성공을 가린다."""

    def __init__(self, over: np.ndarray) -> None:
        self.over = over  # 시연에서 놓던 자리 (x, y)
        self.since: float | None = None
        self.missed = 0
        self.carried = 0.0
        self.dropped_at: np.ndarray | None = None

    def look(self, t: float, held: bool, q: np.ndarray) -> None:
        if held:
            self.since = t if self.since is None else self.since
            self.missed = 0
            self.carried = max(self.carried, t - self.since)
            self.last = tool(q)[:3, 3]
        elif self.since is not None:
            self.missed += 1
            if self.missed >= 3:  # 한두 번 못 알아본 것은 봐준다
                if self.carried >= CARRY_SEC:
                    self.dropped_at = self.last
                self.since = None

    def verdict(self) -> tuple[str, str]:
        if self.since is not None:
            return "BAD", "휴지를 놓지 않고 끝났어요."
        if self.dropped_at is None:
            return "BAD", "휴지를 집지 못했어요."
        off = float(np.hypot(*(self.dropped_at[:2] - self.over)))
        if off > NEAR_BOX:
            return "BAD", f"상자에 가기 전에 놓쳤어요. ({off * 100:.0f}cm 벗어남)"
        return "GOOD", "휴지를 집어 상자 위에서 놓았어요."


class CollectTask(Task):
    """한 번 집어 넣어 보고 기록한다. policy가 없으면 시연을 옮겨서, 있으면 그 모델로 움직인다."""

    kind = "collect"

    def __init__(self, title: str, cameras: Cameras, eyes: Eyes, demos: list[Demo], recording: Recording,
                 policy: ActPolicy | None = None, seconds: float = 20.0) -> None:
        super().__init__(title)
        self.cameras, self.eyes, self.demos, self.rec = cameras, eyes, demos, recording
        self.policy, self.seconds = policy, seconds
        self.start = np.median([d.action[0] for d in demos], axis=0)
        self.note = "준비"

    def say(self, text: str) -> None:
        self.note = text
        self.log.append({"t": round(self.elapsed, 1), "text": text})

    def snapshot(self) -> dict:
        return {**super().snapshot(), "note": self.note}

    def close(self) -> None:
        if self.policy:
            self.policy.close()

    def _now(self, driver: RobotDriver) -> np.ndarray:
        pos = driver.read_position()
        return np.array([pos[n] for n in NAMES])

    def _one_by_one(self, driver: RobotDriver, pose: np.ndarray, order: tuple[str, ...]) -> Iterator[None]:
        for name in order:
            yield from self.move_to(driver, {name: float(pose[NAMES.index(name)])})

    def steps(self, driver: RobotDriver) -> Iterator[None]:
        now = self._now(driver)
        if np.abs(now[1:3] - self.start[1:3]).max() > 15:
            raise TaskFailed("팔을 접은 자세에서 시작해 주세요.")
        self.say("시연을 시작하던 자세로 가요")
        # 접힌 팔은 팔꿈치와 손목부터 움직여야 그리퍼가 바닥에서 멀어진다.
        yield from self._one_by_one(driver, self.start, ("elbow_flex", "wrist_flex", "shoulder_lift", "wrist_roll",
                                                         "shoulder_pan", "gripper"))
        yield from self._pause(0.5)
        self.say("휴지를 찾고 있어요")
        spot, box = yield from self._find(driver)
        try:
            index, path = nearest(self.demos, spot, driver.limits(), box)
        except TooFar as e:
            raise TaskFailed(str(e)) from e
        demo = self.demos[index]
        over = tool(demo.state[demo.release])[:2, 3]
        self.judge = Judge(over if box is None or demo.box is None else over + box - demo.box)
        x, y = spot * 100
        self.rec.phase = "recording"
        if self.policy:
            self.say(f"휴지는 앞으로 {x:.0f}cm, 왼쪽으로 {y:.0f}cm. 모델로 움직여요")
            yield from self._watch(driver, self.play(driver, self.policy, self.seconds))
        else:
            self.say(f"휴지는 앞으로 {x:.0f}cm, 왼쪽으로 {y:.0f}cm. 시연 {index + 1}번을 옮겨 움직여요")
            yield from self._watch(driver, self._follow(driver, path))
        self.rec.phase = "waiting"
        if self.rec.problem:
            raise TaskFailed(self.rec.problem)
        self.rec.grade, self.rec.reason = self.judge.verdict()
        self.say(self.rec.reason)
        # 시연을 거꾸로 접던 순서. 어깨가 먼저 뒤로 가야 그리퍼가 상자와 바닥에서 멀어진다.
        yield from self._one_by_one(driver, self.start, ("shoulder_lift", "elbow_flex", "shoulder_pan", "wrist_flex",
                                                         "wrist_roll", "gripper"))

    def _pause(self, seconds: float) -> Iterator[None]:
        until = self.elapsed + seconds
        while self.elapsed < until:
            yield

    def _find(self, driver: RobotDriver) -> Generator[None, None, tuple[np.ndarray, np.ndarray | None]]:
        """(휴지 자리, 상자 자리). 상자가 안 보이면 시연 때와 같은 자리에 있다고 본다."""
        seen: list[np.ndarray] = []
        boxes: list[np.ndarray] = []
        for _ in range(LOOKS * 3):
            jpeg, q = self.cameras.latest("wrist"), self._now(driver)
            if jpeg and (at := self.eyes.locate(jpeg, q)) is not None:
                seen.append(at)
            if jpeg and (at := self.eyes.locate_box(jpeg, q)) is not None:
                boxes.append(at)
            if len(seen) >= LOOKS:
                break
            yield from self._pause(0.1)
        if len(seen) < LOOKS:
            raise TaskFailed("손목 카메라에서 휴지를 찾지 못했어요. 시연 때 놓던 자리에 놓아 주세요.")
        if np.ptp(seen, axis=0).max() > SPREAD:
            raise TaskFailed("휴지 위치가 볼 때마다 달라요. 움직이지 않는지 확인해 주세요.")
        return np.median(seen, axis=0), np.median(boxes, axis=0) if len(boxes) >= LOOKS / 2 else None

    def _watch(self, driver: RobotDriver, moving: Iterator[None]) -> Iterator[None]:
        """움직이는 동안 손목 카메라로 휴지를 들고 있는지 본다."""
        due = self.elapsed
        for _ in moving:
            if self.elapsed >= due and (jpeg := self.cameras.latest("wrist")):
                due = self.elapsed + CHECK_SEC
                self.judge.look(self.elapsed, self.eyes.held(jpeg), self._now(driver))
            yield

    def _follow(self, driver: RobotDriver, path: np.ndarray) -> Iterator[None]:
        fps, begin = self.demos[0].fps, self.elapsed
        while (i := (self.elapsed - begin) * fps) < len(path) - 1:
            k = int(i)
            q = path[k] + (path[k + 1] - path[k]) * (i - k)
            driver.set_target(dict(zip(NAMES, map(float, q), strict=True)), fast=True)
            yield
        driver.hold()
