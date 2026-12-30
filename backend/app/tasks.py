"""로봇을 스스로 움직이는 작업의 공통 틀. 제어 루프가 매 주기 tick을 부른다."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from .policy import Policy, PolicyPlayer
from .robot import RobotDriver

REACHED = 1.5  # 목표와의 차이가 이보다 작으면 도착한 것으로 본다
MOVE_TIMEOUT = 10.0


class TaskFailed(Exception):
    """사용자에게 그대로 보여 줄 이유와 함께 작업을 끝낸다."""


class Task(ABC):
    """steps를 제너레이터로 적는다. yield 한 번이 제어 주기 하나라서, 오래 걸리는 동작도 위에서 아래로 읽힌다."""

    kind: str
    can_pause = False

    def __init__(self, title: str) -> None:
        self.title = title
        self.elapsed = 0.0
        self.dt = 0.0
        self.paused = False
        self.log: list[dict] = []
        self._steps: Iterator[None] | None = None

    @abstractmethod
    def steps(self, driver: RobotDriver) -> Iterator[None]: ...

    def tick(self, driver: RobotDriver, dt: float) -> bool:
        """한 주기 진행하고, 끝났으면 True."""
        if self._steps is None:
            self._steps = self.steps(driver)
        self.elapsed += dt
        self.dt = dt
        try:
            next(self._steps)
        except StopIteration:
            return True
        return False

    def snapshot(self) -> dict:
        return {"kind": self.kind, "title": self.title, "elapsed": round(self.elapsed, 1), "paused": self.paused}

    def move_to(self, driver: RobotDriver, target: dict[str, float]) -> Iterator[None]:
        driver.set_target(target)
        until = self.elapsed + MOVE_TIMEOUT
        while True:
            pos = driver.read_position()
            if all(abs(pos[n] - v) < REACHED for n, v in target.items()):
                return
            if self.elapsed > until:
                raise TaskFailed(f"{MOVE_TIMEOUT:.0f}초 안에 목표 자세에 도착하지 못했어요.")
            yield

    def play(self, driver: RobotDriver, policy: Policy, seconds: float) -> Iterator[None]:
        player = PolicyPlayer(policy)
        until = self.elapsed + seconds
        while self.elapsed < until:
            try:
                player.tick(driver, self.dt)
            except ValueError as e:
                raise TaskFailed(str(e)) from e
            yield
        driver.hold()


class PolicyTask(Task):
    """추론: 학습한 모델로 정한 시간 동안 로봇을 움직인다."""

    kind = "policy"

    def __init__(self, title: str, policy: Policy, seconds: float, start: dict[str, float] | None) -> None:
        super().__init__(title)
        self.policy, self.seconds, self.start = policy, seconds, start

    def steps(self, driver: RobotDriver) -> Iterator[None]:
        if self.start:
            yield from self.move_to(driver, self.start)
        self.elapsed = 0.0  # 준비 자세로 가는 시간은 빼고 센다
        yield from self.play(driver, self.policy, self.seconds)

    def snapshot(self) -> dict:
        return {**super().snapshot(), "seconds": self.seconds}
