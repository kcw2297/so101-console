"""시연을 사람 손 없이 모은다. 휴지를 찾고, 사람의 시연을 그 자리로 옮겨 실행하고, 성공했는지 판정한다.

모델을 실행할 때도 같은 틀로 기록하고 판정한다. 그래서 잘된 실행은 그대로 다음 학습의 데이터가 된다.
물건을 제자리로 돌려놓는 일과 다음 한 번을 시작하는 일은 사람이 한다.
"""

from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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
from .warp import TWIST_SEC, Demo, TooFar, aim, enclose, level, moments, nearest

AUTO, TRIAL = "자동 시연", "모델 실행"  # 스스로 기록한 에피소드에 붙이는 태그
LOOKS = 8  # 휴지 위치는 여러 번 보고 가운데 값을 쓴다
SPREAD = 0.025  # 볼 때마다 달라져도 되는 폭 (m)
SEE_BOX = {"elbow_flex": -12.0, "wrist_flex": -7.0}  # 시작 자세에서 이만큼 들면 상자의 앞면이 보인다 (도)
# 휴지를 찾을 때 시작 자세에서 차례로 바꿔 보는 자세 (도). 집을 수 있는 바닥 대부분을 덮고, 손가락은 시작 자세보다 낮아지지 않는다.
LOOK_AROUND = ({}, {"shoulder_pan": -18.0}, {"shoulder_pan": 18.0}, {"elbow_flex": -40.0, "wrist_flex": 60.0})
# 사람은 상자의 오른쪽 앞 모서리 가까이에 놓았다. 오차가 겹쳐도 들어가도록 왼쪽으로 옮겨 가운데에 가깝게 놓는다 (m)
INTO_BOX = np.array([0.0, 0.025])
HOVER = 0.03  # 집는 높이보다 이만큼 위까지만 미리 가 본다 (m)
LOW = 0.004  # 닫기 직전, 집는 높이 바로 위에서 한 번 더 본다 (m)
DEEPER = 0.010  # 실제로 집어 보니 휴지가 이만큼 더 앞에 있었다 (m)
FAR_OFF = 0.03  # 가까이에서 본 자리가 위에서 본 자리와 이보다 다르면 가려서 잘못 본 것이다 (m)
CLOSE_ENOUGH = 0.01  # 다시 봐도 휴지 자리가 이만큼 안에서 같으면 집으러 간다 (m)
SETTLED = 0.004  # 두 손가락 사이에서 다시 봐도 이만큼 안에서 같으면 집는다 (m)
SCOUTS = 4
LAG_SEC = 0.043  # 녹화된 화면은 관절 값보다 이만큼 늦다
CHECK_SEC = 0.15
CARRY_SEC = 1.5  # 들어 올린 뒤 이만큼은 계속 들고 있어야 집은 것으로 본다
SHUT = 25.0  # 그리퍼가 이보다 벌어져 있으면 들고 있는 것이 아니다 (%)
PICK_BELOW, RISE = 0.08, 0.05  # 이보다 낮은 데서 쥐기 시작해야 하고, 이만큼 올라간 뒤부터 시간을 센다 (m)
NEAR_BOX = 0.07  # 시연에서 놓던 자리와 이만큼 가까우면 상자 위로 본다


class Eyes(Protocol):
    """손목 카메라 화면을 읽는 쪽 (vision.py)."""

    def locate(self, jpeg: bytes, q: np.ndarray) -> np.ndarray | None: ...
    def core(self, jpeg: bytes, q: np.ndarray) -> np.ndarray | None: ...
    def locate_box(self, jpeg: bytes, q: np.ndarray) -> np.ndarray | None: ...
    def held(self, jpeg: bytes) -> bool: ...


def _middle(look, path: Path, state: np.ndarray, frames: Iterable[int]) -> np.ndarray | None:
    """여러 화면에서 본 자리의 가운데 값."""
    seen = [at for i in frames if (at := look(read_image(path, "wrist", i), state[i])) is not None]
    return np.median(seen, axis=0) if len(seen) >= LOOKS / 2 else None


def _hover(look, path: Path, state: np.ndarray, grasp: int, fps: int,
           above: float) -> tuple[int, np.ndarray] | None:
    """집으러 내려가기 전에 휴지가 마지막으로 잘 보이던 (프레임, 자리)."""
    t = np.arange(len(state))
    then = np.stack([np.interp(t - LAG_SEC * fps, t, joint) for joint in state.T], axis=1)
    floor = tool(state[grasp])[2, 3] + above
    seen: list[tuple[int, np.ndarray]] = []
    for i in range(grasp, 0, -1):
        if tool(state[i])[2, 3] >= floor and (at := look(read_image(path, "wrist", i), then[i])) is not None:
            seen.append((i, at))
            last = seen[-4:]
            if len(last) == 4 and last[0][0] - i <= 6 and np.ptp([at for _, at in last], axis=0).max() < SPREAD:
                return last[1][0], np.median([at for _, at in last], axis=0)
    return None


def load_demos(paths: list[Path], fps: int, eyes: Eyes) -> list[Demo]:
    """본보기로 쓸 수 있는 시연만 고른다. 한 번에 집지 못하고 다시 집은 시연은 뺀다."""
    out, boxes = [], []
    for path in paths:
        e = read_episode(path)
        state, action = np.array(e["state"], float), np.array(e["action"], float)
        if (box := _middle(eyes.locate_box, path, state, range(0, len(state), 3))) is not None:
            boxes.append(box)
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
        # 실행할 때와 같은 자세, 같은 방법으로 본 자리여야 서로 비교할 수 있다.
        if (spot := _middle(eyes.locate, path, state, range(LOOKS))) is None:
            continue
        if (hover := _hover(eyes.locate, path, state, grasp, fps, HOVER)) is None:
            continue
        closing = open_at + int(np.argmax(action[open_at: grasp + 1, 5] < before.max() - 6))
        low = _hover(eyes.locate, path, state, closing, fps, LOW) or (None, None)
        # 닫으라고 한 뒤 손가락이 실제로 다 닫히기까지 조금 걸린다.
        out.append(Demo(path, fps, state, action, min(grasp + int(0.2 * fps), release - 1), release, spot,
                        hover=hover[0], near=hover[1], low=low[0], low_near=low[1]))
    # 상자가 안 보이는 시연도 있다. 녹화하는 동안 상자는 그대로 두었다고 본다.
    box = np.median(boxes, axis=0) if boxes else None
    return [replace(d, box=box) for d in out]


class Judge:
    """들고 있던 구간과 놓은 자리로 성공을 가린다."""

    def __init__(self, over: np.ndarray) -> None:
        self.over = over  # 시연에서 놓던 자리 (x, y)
        self.since: float | None = None
        self.up: float | None = None  # 들고 올라간 때
        self.missed = 0
        self.carried = 0.0
        self.dropped_at: np.ndarray | None = None

    def look(self, t: float, held: bool, q: np.ndarray) -> None:
        at = tool(q)[:3, 3]
        # 빈손으로 흰 상자 위를 지날 때를 쥔 것으로 보지 않도록, 쥐는 것은 바닥 가까이에서만 시작된다.
        if held and q[5] < SHUT and (self.since is not None or at[2] < PICK_BELOW):
            if self.since is None:
                self.since, self.low, self.up = t, at[2], None
            self.missed = 0
            if self.up is None and at[2] > self.low + RISE:
                self.up = t
            if self.up is not None:
                self.carried = max(self.carried, t - self.up)
            self.last = at
        elif self.since is not None:
            self.missed += 1
            if self.missed >= 3:  # 한두 번 못 알아본 것은 봐준다
                if self.carried >= CARRY_SEC:
                    self.dropped_at = self.last
                self.since = None

    def verdict(self) -> tuple[str, str]:
        if self.since is not None and self.up is not None and self.carried >= CARRY_SEC:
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
        spot = yield from self._look_around(driver)
        box = None
        if self.demos[0].box is not None:
            self.say("상자를 찾고 있어요")
            yield from self._one_by_one(driver, self._from_start(SEE_BOX), tuple(SEE_BOX))
            yield from self._pause(0.5)
            box = (yield from self._find(driver, self.eyes.locate_box, "상자")) + INTO_BOX
            yield from self._one_by_one(driver, self.start, tuple(reversed(SEE_BOX)))
        self.spot = spot
        index, path = yield from self._plan(driver, spot, box)
        if not self.policy:
            path = yield from self._scout(driver, spot, box, index, path)
        demo = self.demos[index]
        over = tool(demo.state[demo.release])[:2, 3]
        self.judge = Judge(over if box is None else over + box - demo.box)
        x, y = self.spot * 100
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

    def _from_start(self, by: dict[str, float]) -> np.ndarray:
        return self.start + [by.get(n, 0.0) for n in NAMES]

    def _look_around(self, driver: RobotDriver) -> Generator[None, None, np.ndarray]:
        """시작 자세에서 안 보이면 둘러본다. 여기서는 몇 cm 틀려도 휴지 위에서 다시 보고 고친다."""
        for by in LOOK_AROUND:
            yield from self._one_by_one(driver, self._from_start(by), tuple(by))
            yield from self._pause(0.5)
            try:
                spot, error = (yield from self._find(driver, self.eyes.locate, "휴지")), None
            except TaskFailed as e:
                spot, error = None, e
            yield from self._one_by_one(driver, self.start, tuple(reversed(by)))
            if error is None:
                return spot
            if by is not LOOK_AROUND[-1]:
                self.say("안 보여서 다른 자세에서 찾아봐요")
        raise error

    def _pause(self, seconds: float) -> Iterator[None]:
        until = self.elapsed + seconds
        while self.elapsed < until:
            yield

    def _plan(self, driver: RobotDriver, spot: np.ndarray, box: np.ndarray | None,
              only: int | None = None, view: str = "spot",
              pick: tuple[float, float] | None = None) -> Generator[None, None, tuple[int, np.ndarray]]:
        """경로 계산은 1초 넘게 걸리기도 해서 따로 돌린다. 그동안에도 제어 루프는 멈추지 않는다."""
        # 본 자리의 오차는 시연마다 달라서, 다시 보고 고칠 때는 같은 시연(only)을 쓴다.
        demos = self.demos if only is None else [self.demos[only]]
        pool = ThreadPoolExecutor(1)
        job = pool.submit(nearest, demos, spot, driver.limits(), box, view, pick)
        pool.shutdown(wait=False)  # 정지를 눌렀을 때 계산이 끝나기를 기다리지 않는다
        while not job.done():
            yield
        try:
            index, path = job.result()
            return (index if only is None else only), path
        except TooFar as e:
            raise TaskFailed(str(e)) from e

    def _find(self, driver: RobotDriver, look: Callable[[bytes, np.ndarray], np.ndarray | None],
              what: str) -> Generator[None, None, np.ndarray]:
        seen: list[np.ndarray] = []
        for _ in range(LOOKS * 3):
            jpeg = self.cameras.latest("wrist")
            if jpeg and (at := look(jpeg, self._now(driver))) is not None:
                seen.append(at)
                if len(seen) == LOOKS:
                    break
            yield from self._pause(0.1)
        if len(seen) < LOOKS:
            raise TaskFailed(f"손목 카메라에서 {what}를 찾지 못했어요. 시연 때 놓던 자리에 놓아 주세요.")
        # 바닥에 비친 빛을 가끔 잘못 본다. 대부분이 한곳에 모여 있으면 그곳을 믿는다.
        near = np.linalg.norm(seen - np.median(seen, axis=0), axis=1) < SPREAD / 2
        if near.sum() < LOOKS * 0.6:
            raise TaskFailed(f"{what} 위치가 볼 때마다 달라요. 움직이지 않는지 확인해 주세요.")
        return np.median(np.array(seen)[near], axis=0)

    def _scout(self, driver: RobotDriver, spot: np.ndarray, box: np.ndarray | None, index: int,
               path: np.ndarray) -> Generator[None, None, np.ndarray]:
        """휴지 위와 집기 직전 높이까지 차례로 가서 다시 보고 돌아온다. 집을 자리가 더 바뀌지 않을 때까지 고친다.

        멀리서는 휴지가 손가락에 가려 몇 cm씩 잘못 보인다. 시연과 같은 자세에서 보고 시연과 비교하면 그런
        오차가 지워진다. 미리 가 보는 것은 기록하지 않아서, 저장되는 동작은 한 번에 이어진다.
        """
        demo, best = self.demos[index], (spot, "spot")
        core: np.ndarray | None = None  # 마지막으로 다시 본 휴지의 가장 밝은 곳

        def off(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.linalg.norm(tool(a[demo.grasp])[:2, 3] - tool(b[demo.grasp])[:2, 3]))

        for view, frame, where in (("near", demo.hover, "휴지 위"), ("low_near", demo.low, "집기 직전 높이")):
            if frame is None:
                continue
            above, trusted, before = path, best, core
            for _ in range(SCOUTS):
                self.say(f"시연 {index + 1}번으로 {where}까지 가서 다시 봐요")
                way = path[: frame + 1]
                yield from self._follow(driver, way)
                yield from self._pause(0.6)
                try:
                    seen = yield from self._find(driver, self.eyes.locate, "휴지")
                    core = yield from self._core(driver, seen)
                except TaskFailed:
                    if view == "near":
                        raise
                    seen = None
                yield from self._follow(driver, way[::-1])
                if seen is None:
                    self.say("가까이에서는 휴지가 가려서 앞에서 본 자리로 가요")
                    break
                _, path_now = yield from self._plan(driver, seen, box, index, view)
                moved = off(path_now, path)
                self.say(f"{where}에서 {moved * 100:.1f}cm 다르게 보여요")
                if view == "low_near" and off(path_now, above) > FAR_OFF:
                    self.say("너무 달라서 휴지 위에서 본 자리로 가요")
                    path, best, core = above, trusted, before
                    break
                path, best = path_now, (seen, view)
                if moved < CLOSE_ENOUGH:
                    break
            else:
                if view == "near":
                    raise TaskFailed("휴지 자리가 볼 때마다 달라서 집으러 가지 않았어요.")
        self.spot = best[0]
        if core is None:
            self.say("휴지의 바깥 테두리로 맞춰요")
            return (yield from self._reach(driver, box, index, best, core))
        # 휴지가 두 손가락 사이에 오면 손가락에 가리지 않는다. 그 자세에서 다시 보고, 더 바뀌지 않으면 집는다.
        for _ in range(SCOUTS):
            path = yield from self._reach(driver, box, index, best, core)
            way = path[: demo.low + int(TWIST_SEC * demo.fps) + 1]
            self.say(f"시연 {index + 1}번으로 휴지를 두 손가락 사이에 두고 다시 봐요")
            yield from self._follow(driver, way)
            yield from self._pause(0.6)
            seen = yield from self._core(driver, core)
            yield from self._follow(driver, way[::-1])
            if seen is None:
                raise TaskFailed("두 손가락 사이에서 휴지가 보이지 않아서 집으러 가지 않았어요.")
            moved = float(np.linalg.norm(seen - core))
            self.say(f"두 손가락 사이에서 {moved * 1000:.0f}mm 다르게 보여요")
            core = seen
            if moved < SETTLED:
                break
        self.spot = core
        return (yield from self._reach(driver, box, index, best, core))

    def _reach(self, driver: RobotDriver, box: np.ndarray | None, index: int, best: tuple[np.ndarray, str],
               core: np.ndarray | None) -> Generator[None, None, np.ndarray]:
        """휴지를 두 손가락 사이에 두고 집는 동작."""
        demo = self.demos[index]
        try:
            pick = aim(demo, best[0], best[1], DEEPER) if core is None else enclose(demo, core)
            _, path = yield from self._plan(driver, best[0], box, index, best[1], pick)
            return level(path, demo)
        except TooFar as e:
            raise TaskFailed(str(e)) from e

    def _core(self, driver: RobotDriver, spot: np.ndarray) -> Generator[None, None, np.ndarray | None]:
        """spot에 있는 휴지의 가장 밝은 곳을 여러 번 보고 가운데 값을 쓴다."""
        seen: list[np.ndarray] = []
        for _ in range(LOOKS):
            jpeg = self.cameras.latest("wrist")
            at = self.eyes.core(jpeg, self._now(driver)) if jpeg else None
            if at is not None and np.linalg.norm(at - spot) < SPREAD:
                seen.append(at)
            yield from self._pause(0.1)
        return np.median(seen, axis=0) if len(seen) >= LOOKS / 2 else None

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
