"""SO-101의 순기구학과, 시연을 다른 자리로 옮길 때 쓰는 역기구학. 길이는 미터, 각도는 도."""

import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import numpy as np

from .joints import NAMES

URDF = Path(__file__).resolve().parents[2] / "frontend/public/so101/so101.urdf"
CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper_frame_joint"]
PITCH = ["shoulder_lift", "elbow_flex", "wrist_flex"]  # 팔이 놓인 세로 평면 안에서 움직이는 관절


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


@cache
def _chain() -> list[tuple[np.ndarray, np.ndarray | None]]:
    """관절마다 (앞 관절에서 본 위치와 방향, 도는 축). 화면의 3D 로봇과 같은 파일을 읽는다."""
    joints = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
    out = []
    for name in CHAIN:
        j = joints[name]
        r, p, y = map(float, j.find("origin").get("rpy").split())
        fixed = np.eye(4)
        fixed[:3, :3] = _rotation((0, 0, 1), y) @ _rotation((0, 1, 0), p) @ _rotation((1, 0, 0), r)
        fixed[:3, 3] = [float(v) for v in j.find("origin").get("xyz").split()]
        axis = None if j.get("type") == "fixed" else np.array([float(v) for v in j.find("axis").get("xyz").split()])
        out.append((fixed, axis))
    return out


def tool(q: np.ndarray) -> np.ndarray:
    """관절 값(NAMES 순서)에서 그리퍼 끝의 위치와 방향(4x4)."""
    at = np.eye(4)
    for i, (fixed, axis) in enumerate(_chain()):
        at = at @ fixed
        if axis is not None:
            turn = np.eye(4)
            turn[:3, :3] = _rotation(axis, np.radians(q[i]))
            at = at @ turn
    return at


def pan_axis() -> np.ndarray:
    return _chain()[0][0][:2, 3]


def polar(xy: np.ndarray) -> tuple[float, float]:
    """받침이 도는 축에서 본 (거리 m, 방향 도)."""
    dx, dy = np.asarray(xy, float) - pan_axis()
    return float(np.hypot(dx, dy)), float(np.degrees(np.arctan2(dy, dx)))


PAN_SIGN = 1.0 if polar(tool(np.array([10.0, 0, 0, 0, 0, 0]))[:2, 3])[1] > polar(tool(np.zeros(6))[:2, 3])[1] else -1.0


def _plane(q: np.ndarray) -> np.ndarray:
    """세로 평면 안에서 본 (거리, 높이, 기울기 라디안)."""
    at = tool(q)
    return np.array([polar(at[:2, 3])[0], at[2, 3], np.radians(q[1] + q[2] + q[3])])


def move(q: np.ndarray, turn: float, reach: float, lift: float = 0.0) -> np.ndarray | None:
    """그리퍼 높이와 기울기는 두고 받침 축 둘레로 turn도 돌리고 reach만큼 뻗은 관절 값. 닿지 않으면 None."""
    out = np.array(q, float)
    if reach or lift:
        want = _plane(out) + [reach, lift, 0]
        idx = [NAMES.index(n) for n in PITCH]
        for _ in range(40):
            now = _plane(out)
            err = want - now
            if np.hypot(err[0], err[1]) < 2e-5 and abs(err[2]) < 2e-4:
                break
            jac = np.empty((3, 3))
            for k, i in enumerate(idx):
                step = out.copy()
                step[i] += 0.05
                jac[:, k] = (_plane(step) - now) / 0.05
            # 팔을 거의 다 편 곳에서 관절이 튀지 않게 감쇠를 둔다.
            scale = np.array([10.0, 10.0, 1.0])
            a = scale[:, None] * jac
            step = a.T @ np.linalg.solve(a @ a.T + 1e-7 * np.eye(3), scale * err)
            out[idx] += np.clip(step, -5, 5)
        else:
            return None
    out[0] += PAN_SIGN * turn
    return out
