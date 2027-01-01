"""SO-101 관절 정의. 각도는 도(degree), 그리퍼는 LeRobot 관례대로 0(닫힘)~100(열림)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Joint:
    name: str
    label: str
    lower: float
    upper: float
    unit: str
    max_speed: float  # 초당 변화량 상한


JOINTS: tuple[Joint, ...] = (
    Joint("shoulder_pan", "받침 회전", -110.0, 110.0, "deg", 90.0),
    Joint("shoulder_lift", "어깨", -100.0, 100.0, "deg", 90.0),
    Joint("elbow_flex", "팔꿈치", -96.8, 96.8, "deg", 90.0),
    Joint("wrist_flex", "손목 위아래", -95.0, 95.0, "deg", 120.0),
    Joint("wrist_roll", "손목 회전", -157.2, 162.8, "deg", 120.0),
    Joint("gripper", "그리퍼", 0.0, 100.0, "%", 150.0),
)
BY_NAME = {j.name: j for j in JOINTS}
NAMES = [j.name for j in JOINTS]


LIMITS = {j.name: (j.lower, j.upper) for j in JOINTS}


def validate_pose(pose: dict[str, float], limits: dict[str, tuple[float, float]] = LIMITS) -> dict[str, float]:
    """알 수 없는 관절과 범위를 벗어난 값을 조용히 자르지 않고 거부한다."""
    for name, value in pose.items():
        joint = BY_NAME.get(name)
        if joint is None:
            raise ValueError(f"알 수 없는 관절이에요: {name}")
        lower, upper = limits[name]
        if not lower <= value <= upper:  # NaN도 여기서 걸린다
            raise ValueError(f"{joint.label} 값은 {lower:g}~{upper:g} 사이여야 해요.")
    return pose
