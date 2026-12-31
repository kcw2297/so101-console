"""시연 하나를 물건이 놓인 자리에 맞게 바꾼다. 새 시연을 사람 손 없이 만드는 방법이다.

사람이 보여 준 동작의 모양은 그대로 두고, 집는 순간의 그리퍼만 새 자리로 옮긴다. 떠날 때의 자세와
내려놓는 자리는 원래와 같으므로, 그 사이를 부드럽게 이어 준다.

    출발 ──(점점 옮김)──▶ 집기 직전 ══(다 옮긴 채로)══▶ 집음 ──(점점 되돌림)──▶ 놓기
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .joints import JOINTS
from .kinematics import move, polar, tool

SETTLE_SEC = 1.0  # 집기 전 이만큼은 다 옮긴 자리에서 원래 동작대로 내려간다
LIFT_SEC = 0.5  # 집은 뒤 이만큼 들어 올리고 나서 되돌리기 시작한다
MAX_REACH = 0.05  # 원래 시연에서 이보다 멀면 손목 기울기나 높이를 믿을 수 없다
MAX_TURN = 25.0
CLOSE_DROP = 10.0  # 그리퍼를 이만큼 닫아야 집으려는 동작으로 본다


class TooFar(ValueError):
    """시연을 옮겨서는 닿을 수 없는 자리."""


@dataclass(frozen=True)
class Demo:
    path: Path
    fps: int
    state: np.ndarray  # (프레임, 관절)
    action: np.ndarray
    grasp: int  # 그리퍼를 다 오므린 프레임
    release: int  # 다시 벌리기 시작한 프레임

    @property
    def spot(self) -> np.ndarray:
        """시연에서 물건을 집은 자리(로봇 기준 x, y)."""
        return tool(self.state[self.grasp])[:2, 3]


def moments(gripper: np.ndarray, fps: int) -> tuple[int, int]:
    """그리퍼 값만 보고 집은 프레임과 놓기 시작한 프레임을 찾는다."""
    g = np.convolve(np.pad(gripper, 2, "edge"), np.ones(5) / 5, "valid")
    best, hold = None, int(0.5 * fps)
    i = 0
    while i < len(g) - 1:  # 닫힌 채로 가장 오래 버틴 구간이 물건을 들고 있던 때다
        peak = g[max(0, i - 2 * fps):i + 1].max()
        if peak - g[i] >= CLOSE_DROP and abs(g[min(i + 3, len(g) - 1)] - g[i]) < 1.0:
            end = i
            while end < len(g) - 1 and g[end + 1] < g[i] + CLOSE_DROP / 2:
                end += 1
            if end < len(g) - 1 and end - i >= hold and (best is None or end - i > best[1] - best[0]):
                best = (i, end)
            i = end
        i += 1
    if best is None:
        raise ValueError("물건을 집었다 놓는 동작을 찾지 못했어요.")
    return best


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def weights(demo: Demo) -> np.ndarray:
    """프레임마다 새 자리로 얼마나 옮길지 (0~1)."""
    t = np.arange(len(demo.action))
    # 접힌 팔을 펴기 시작한 뒤에 옮긴다. 접힌 채로 돌면 물건을 칠 수 있다.
    away = np.abs(demo.action[:, 1:4] - demo.action[0, 1:4]).max(axis=1) > 10
    leave = int(np.argmax(away)) if away.any() else 0
    ready = max(leave + 1, demo.grasp - int(SETTLE_SEC * demo.fps))
    lifted = min(demo.release - 1, demo.grasp + int(LIFT_SEC * demo.fps))
    return np.minimum(_smooth((t - leave) / (ready - leave)), 1 - _smooth((t - lifted) / (demo.release - lifted)))


def warp(demo: Demo, spot: np.ndarray, limits: dict[str, tuple[float, float]], margin: float = 2.0) -> np.ndarray:
    """물건을 spot에서 집도록 바꾼 동작. 닿지 않거나 관절 범위를 벗어나면 TooFar."""
    r0, a0 = polar(demo.spot)
    r1, a1 = polar(spot)
    reach, turn = r1 - r0, a1 - a0
    if abs(reach) > MAX_REACH or abs(turn) > MAX_TURN:
        raise TooFar("휴지가 시연한 자리에서 너무 멀어요.")
    out = demo.action.astype(float)
    for i, w in enumerate(weights(demo)):
        if w <= 0:
            continue
        q = move(demo.action[i], w * turn, w * reach)
        if q is None:
            raise TooFar("팔이 닿지 않는 자리예요.")
        out[i] = q
    low = np.array([limits[j.name][0] for j in JOINTS])
    high = np.array([limits[j.name][1] for j in JOINTS])
    # 원래 시연도 끝에 닿아 있던 관절은 그만큼 봐준다.
    low, high = np.minimum(low + margin, demo.action.min(axis=0)), np.maximum(high - margin, demo.action.max(axis=0))
    if (out < low - 0.5).any() or (out > high + 0.5).any():
        raise TooFar("그 자리에서는 관절이 움직일 수 있는 범위를 벗어나요.")
    if (np.abs(np.diff(out - demo.action, axis=0))[:, :5].max() * demo.fps) > 60:
        raise TooFar("그 자리로 가려면 팔이 너무 빨리 움직여야 해요.")
    return out


def nearest(demos: list[Demo], spot: np.ndarray, limits: dict[str, tuple[float, float]]) -> tuple[int, np.ndarray]:
    """새 자리와 가장 가까운 시연을 골라 옮긴다. (시연 번호, 동작)"""
    error = TooFar("쓸 수 있는 시연이 없어요.")
    for i in sorted(range(len(demos)), key=lambda i: np.hypot(*(demos[i].spot - spot))):
        try:
            return i, warp(demos[i], spot, limits)
        except TooFar as e:
            error = e
    raise error
