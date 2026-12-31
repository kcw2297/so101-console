"""로봇 드라이버. 콘솔의 나머지 코드는 RobotDriver만 알고, 실제 로봇인지 가상인지 모른다.

가상 로봇은 이 파일에, 실제 SO-101은 hardware.py에 있다.
"""

import math
from abc import ABC, abstractmethod

from .joints import JOINTS, LIMITS, NAMES

HOME = {
    "shoulder_pan": 0.0, "shoulder_lift": -60.0, "elbow_flex": 60.0,
    "wrist_flex": 45.0, "wrist_roll": 0.0, "gripper": 10.0,
}


REACHED = 1.5  # 목표와의 차이가 이보다 작으면 도착한 것으로 본다


class Refused(Exception):
    """로봇이 지금은 할 수 없는 요청. 이유를 사용자에게 그대로 보여 준다."""


class RobotDriver(ABC):
    kind: str
    needs_power = False  # 움직이기 전에 사람이 모터의 힘을 켜야 하는가
    powered = True
    fault: str | None = None
    move_timeout = 10.0

    @abstractmethod
    def step(self, dt: float) -> None:
        """dt초만큼 진행한다. 제어 루프가 일정한 주기로 부른다."""

    @abstractmethod
    def read_position(self) -> dict[str, float]: ...

    @abstractmethod
    def read_target(self) -> dict[str, float]: ...

    @abstractmethod
    def set_target(self, target: dict[str, float], fast: bool = False) -> None:
        """fast는 사람이나 모델이 이어서 움직일 때. 아니면 자세 하나로 천천히 간다."""

    @abstractmethod
    def read_leader(self, t: float) -> dict[str, float]:
        """리더암이 지금 가리키는 자세. t는 텔레오퍼레이션을 켠 뒤 지난 시간(초)."""

    @abstractmethod
    def temperatures(self) -> dict[str, float]: ...

    def hold(self) -> None:
        """그 자리에 멈춘다: 목표를 현재 위치로 맞춘다."""
        self.set_target(self.read_position())

    # ---- 아래는 실제 로봇만 다르게 하는 부분. 기본값은 가상 로봇에 맞춘다. ----
    def open(self) -> None: ...

    def close(self) -> None: ...

    def read_command(self) -> dict[str, float]:
        """모터에 실제로 보낸 목표. 학습 데이터의 action으로 기록한다."""
        return self.read_target()

    def limits(self) -> dict[str, tuple[float, float]]:
        """관절마다 움직일 수 있는 범위. 실제 로봇은 캘리브레이션한 범위라서 조금씩 다르다."""
        return LIMITS

    def check_target(self, target: dict[str, float]) -> None:
        """지금 갈 수 없는 자세면 ValueError."""

    def arrived(self, target: dict[str, float]) -> bool:
        pos = self.read_position()
        return all(abs(pos[n] - v) < REACHED for n, v in target.items())

    def start_teleop(self) -> None: ...

    @property
    def following(self) -> bool:
        """리더암을 따라가고 있는가. 실제 로봇은 자세를 천천히 맞춘 뒤에야 참이 된다."""
        return True

    def follow(self, t: float) -> None:
        self.set_target(self.read_leader(t), fast=True)

    def power_on(self) -> None: ...

    def power_off(self, now: bool) -> None: ...

    def recover(self) -> None: ...

    def info(self) -> dict:
        return {}


# 가상 리더암이 반복하는 동작: (걸리는 시간, 자세). 물건을 집어 상자에 넣는 흐름.
_DEMO = [
    (1.2, HOME),
    (1.5, dict(shoulder_pan=-25, shoulder_lift=10, elbow_flex=20, wrist_flex=60, wrist_roll=0, gripper=70)),
    (1.2, dict(shoulder_pan=-25, shoulder_lift=35, elbow_flex=5, wrist_flex=50, wrist_roll=0, gripper=70)),
    (0.8, dict(shoulder_pan=-25, shoulder_lift=35, elbow_flex=5, wrist_flex=50, wrist_roll=0, gripper=15)),
    (1.2, dict(shoulder_pan=-25, shoulder_lift=-10, elbow_flex=25, wrist_flex=60, wrist_roll=0, gripper=15)),
    (1.5, dict(shoulder_pan=35, shoulder_lift=5, elbow_flex=15, wrist_flex=60, wrist_roll=20, gripper=15)),
    (0.8, dict(shoulder_pan=35, shoulder_lift=5, elbow_flex=15, wrist_flex=60, wrist_roll=20, gripper=75)),
    (1.5, HOME),
]
DEMO_SEC = sum(d for d, _ in _DEMO)


class SimDriver(RobotDriver):
    """속도 제한이 있는 가상 SO-101."""

    kind = "sim"

    def __init__(self) -> None:
        self._pos = dict(HOME)
        self._target = dict(HOME)
        self._load = {n: 0.0 for n in NAMES}

    def step(self, dt: float) -> None:
        for j in JOINTS:
            error = self._target[j.name] - self._pos[j.name]
            limit = j.max_speed * dt
            move = max(-limit, min(limit, error * min(1.0, 12.0 * dt)))
            self._pos[j.name] += move
            speed = abs(move) / dt / j.max_speed if dt > 0 else 0.0
            self._load[j.name] += (speed - self._load[j.name]) * min(1.0, dt / 20.0)

    def read_position(self) -> dict[str, float]:
        return dict(self._pos)

    def read_target(self) -> dict[str, float]:
        return dict(self._target)

    def set_target(self, target: dict[str, float], fast: bool = False) -> None:
        self._target.update(target)

    def read_leader(self, t: float) -> dict[str, float]:
        cycle, t = divmod(t, DEMO_SEC)
        prev = _DEMO[-1][1]
        for duration, pose in _DEMO:
            if t < duration:
                s = t / duration
                s = s * s * (3 - 2 * s)
                # 사람 손처럼 회차마다 조금씩 다르게
                sway = 2.0 * math.sin(cycle * 1.7)
                out = {n: prev[n] + (pose[n] - prev[n]) * s for n in NAMES}
                out["shoulder_pan"] += sway
                return out
            t -= duration
            prev = pose
        return dict(HOME)

    def temperatures(self) -> dict[str, float]:
        return {n: round(31.0 + 14.0 * self._load[n], 1) for n in NAMES}
