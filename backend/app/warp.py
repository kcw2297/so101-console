"""시연 하나를 물건이 놓인 자리에 맞게 바꾼다. 새 시연을 사람 손 없이 만드는 방법이다.

사람이 보여 준 동작의 모양은 그대로 두고, 집는 순간의 그리퍼만 새 자리로 옮긴다. 상자도
옮겨졌으면 내려놓는 순간도 옮기고, 그 사이는 부드럽게 이어 준다.

    출발 ──(점점 옮김)──▶ 집기 직전 ══(다 옮긴 채로)══▶ 집음 ──▶ 상자 위에서 놓기 ──▶ 접기
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .joints import JOINTS
from .kinematics import move, polar, tool

SETTLE_SEC = 1.0  # 집기 전 이만큼은 다 옮긴 자리에서 원래 동작대로 내려간다
LIFT_SEC = 0.5  # 집은 뒤 이만큼 들어 올리고 나서 되돌리기 시작한다
MAX_REACH = 0.065  # 원래 시연에서 이보다 멀면 손목 기울기나 높이를 믿을 수 없다
MAX_TURN = 30.0
# 시연보다 이만큼 낮게 집는다. 움직이는 손가락은 닫힐 때 고정된 손가락보다 12mm 높아서, 덜 내려가면
# 휴지 위로 지나간다. 이만큼 낮춰도 고정된 손가락과 바닥은 계산으로 10mm 떨어져 있다 (m)
LOWER = 0.018
# 집기 직전에 손목을 이 각도까지 돌리고 조금 더 낮춘다. 움직이는 손가락이 닫히며 지나가는 높이가 7mm쯤 낮아진다 (도, m)
LEVEL_ROLL, LEVEL_LOWER = -50.0, 0.002
# 손목을 돌려 집을 때, 고정된 손가락 끝에서 봐서 휴지 테두리의 가운데가 보여야 하는 자리 (앞, 오른쪽, m).
# 휴지를 집은 시도 18 한 번에서 구했다.
MOUTH = (0.007, 0.020)
TWIST_SEC, SQUEEZE_SEC = 1.0, 0.4  # 돌리는 시간과, 다 쥔 채로 기다리는 시간
NUDGE = (0.0, 0.01, 0.02)  # 놓을 자리에 닿지 않으면 이만큼 더 안쪽에 놓는다. 그래도 상자 안이다 (m)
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
    spot: np.ndarray  # 첫 화면에서 본 물건 자리(로봇 기준 x, y). 사람은 끌어와 집기도 해서 그리퍼 자리와 다르다.
    box: np.ndarray | None = None  # 첫 화면에서 본 상자 자리
    hover: int = 0  # 내려가기 직전, 물건이 잘 보이던 프레임
    near: np.ndarray | None = None  # 그때 본 물건 자리
    low: int | None = None  # 닫기 직전, 물건이 보이던 프레임
    low_near: np.ndarray | None = None  # 그때 본 물건 자리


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


def _paths(demo: Demo) -> tuple[np.ndarray, np.ndarray]:
    """프레임마다 물건 자리와 상자 자리의 차이를 얼마나 따를지 (0~1). 집을 때는 물건, 놓을 때는 상자를 따른다."""
    n, sec = len(demo.action), demo.fps
    t = np.arange(n)
    # 접힌 팔을 펴기 시작한 뒤에 옮긴다. 접힌 채로 돌면 물건을 칠 수 있다.
    away = np.flatnonzero(np.abs(demo.action[:, 1:4] - demo.action[0, 1:4]).max(axis=1) > 10)
    leave, home = (int(away[0]), int(away[-1])) if len(away) else (0, n - 1)
    ready = max(leave + 1, demo.grasp - int(SETTLE_SEC * sec))
    lifted = min(demo.release - 2, demo.grasp + int(LIFT_SEC * sec))
    over = max(lifted + 1, demo.release - int(LIFT_SEC * sec))
    done = min(n - 1, demo.release + int(SETTLE_SEC * sec))
    carry = _smooth((t - lifted) / (over - lifted))
    grasp = np.minimum(_smooth((t - leave) / (ready - leave)), 1 - carry)
    return grasp, np.minimum(carry, 1 - _smooth((t - done) / max(home - done, 1)))


def _shift(at: np.ndarray, by: np.ndarray) -> tuple[float, float]:
    """at에 있던 그리퍼를 by만큼 옮기려면 받침을 몇 도 돌리고 얼마나 더 뻗어야 하는지."""
    r0, a0 = polar(at)
    r1, a1 = polar(at + by)
    if abs(r1 - r0) > MAX_REACH or abs(a1 - a0) > MAX_TURN:
        raise TooFar("상자가 시연한 자리에서 너무 멀어요.")
    return a1 - a0, r1 - r0


def aim(demo: Demo, spot: np.ndarray, view: str = "spot") -> tuple[float, float]:
    """물건이 spot에 있을 때 받침을 몇 도 돌리고 얼마나 더 뻗을지.

    받침이 돌면 집게도 같이 돈다. 그래서 물건이 옮겨진 만큼 평행하게 옮기면 물건이 집게의 가운데에서 벗어난다.
    집게에서 본 물건의 앞뒤와 좌우가 시연 때와 같아지는 자리를 찾는다.
    """
    r0, a0 = polar(tool(demo.state[demo.grasp])[:2, 3])
    r1, a1 = polar(getattr(demo, view))  # 시연에서 같은 자세로 본 자리
    ahead, side = r1 * np.cos(np.radians(a1 - a0)), r1 * np.sin(np.radians(a1 - a0))
    r, a = polar(spot)
    turn = a - np.degrees(np.arcsin(side / r)) - a0
    reach = np.sqrt(r * r - side * side) - ahead
    if abs(reach) > MAX_REACH or abs(turn) > MAX_TURN:
        raise TooFar("휴지가 시연한 자리에서 너무 멀어요.")
    return float(turn), float(reach)


def mouth(q: np.ndarray) -> np.ndarray:
    """관절 값이 q일 때 두 손가락 사이(MOUTH)의 바닥 자리."""
    at = tool(q)[:2, 3]
    a = np.radians(polar(at)[1])
    return at + MOUTH[0] * np.array([np.cos(a), np.sin(a)]) + MOUTH[1] * np.array([np.sin(a), -np.cos(a)])


def enclose(demo: Demo, spot: np.ndarray) -> tuple[float, float]:
    """집을 때 spot이 두 손가락 사이(MOUTH)에 오려면 받침을 몇 도 돌리고 얼마나 더 뻗을지."""
    r0, a0 = polar(tool(demo.state[demo.grasp])[:2, 3])
    r, a = polar(spot)
    side = np.arcsin(MOUTH[1] / r)
    turn, reach = a + np.degrees(side) - a0, r * np.cos(side) - MOUTH[0] - r0
    if abs(reach) > MAX_REACH or abs(turn) > MAX_TURN:
        raise TooFar("휴지가 시연한 자리에서 너무 멀어요.")
    return float(turn), float(reach)


def warp(demo: Demo, spot: np.ndarray, limits: dict[str, tuple[float, float]], box: np.ndarray | None = None,
         margin: float = 2.0, lower: float = 0.0, view: str = "spot",
         pick: tuple[float, float] | None = None) -> np.ndarray:
    """물건을 spot에서 집어 box에 놓도록 바꾼 동작. 닿지 않거나 관절 범위를 벗어나면 TooFar.

    spot과 box는 시연 때와 같은 방법(view)으로 본 자리다. 둘을 비교해서만 쓰므로 카메라 보정이 조금 틀려도 서로 지워진다.
    pick을 주면 spot 대신 그만큼 돌리고 뻗는다.
    """
    pick = pick or aim(demo, spot, view)
    drop = (0.0, 0.0)
    if box is not None and demo.box is not None:
        drop = _shift(tool(demo.state[demo.release])[:2, 3], np.asarray(box) - demo.box)
    # 마지막으로 다시 보는 자세를 지나서 낮추고, 다 쥔 뒤에 원래 높이로 돌아온다.
    t, down = np.arange(len(demo.action)), demo.grasp - int(SETTLE_SEC * demo.fps) if demo.low is None else demo.low
    dip = lower * np.minimum(_smooth((t - down) / (LIFT_SEC * demo.fps)),
                             1 - _smooth((t - demo.grasp) / (LIFT_SEC * demo.fps)))
    out = demo.action.astype(float)
    for i, (g, d) in enumerate(zip(*_paths(demo), strict=True)):
        if g <= 0 and d <= 0:
            continue
        q = move(demo.action[i], g * pick[0] + d * drop[0], g * pick[1] + d * drop[1], -float(dip[i]))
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


def level(path: np.ndarray, demo: Demo) -> np.ndarray:
    """집기 직전에 멈춰 손목을 돌려 두 손가락의 높이를 비슷하게 하고, 쥔 뒤에 들면서 되돌리는 동작을 끼워 넣는다.

    손목을 돌려도 고정된 손가락의 끝은 제자리에 있다.
    """
    if demo.low is None:
        return path
    twist, squeeze = int(TWIST_SEC * demo.fps), int(SQUEEZE_SEC * demo.fps)
    at = np.r_[: demo.low, np.full(twist, demo.low), demo.low: demo.grasp, np.full(squeeze, demo.grasp), demo.grasp: len(path)]
    t, held = np.arange(len(at)), demo.grasp + twist + squeeze
    weight = _smooth((t - demo.low) / twist) * (1 - _smooth((t - held - LIFT_SEC * demo.fps) / twist))
    out = path[at].astype(float)
    for i in np.flatnonzero(weight):
        q = out[i].copy()
        q[4] += weight[i] * (LEVEL_ROLL - q[4])
        was, now = tool(out[i])[:3, 3], tool(q)[:3, 3]
        (r0, a0), (r1, a1) = polar(was[:2]), polar(now[:2])
        moved = move(q, a0 - a1, r0 - r1, float(was[2] - now[2] - weight[i] * LEVEL_LOWER))
        if moved is None:
            raise TooFar("팔이 닿지 않는 자리예요.")
        out[i] = moved
    return out


def nearest(demos: list[Demo], spot: np.ndarray, limits: dict[str, tuple[float, float]],
            box: np.ndarray | None = None, view: str = "spot",
            pick: tuple[float, float] | None = None) -> tuple[int, np.ndarray]:
    """새 자리로 옮길 시연을 골라 옮긴다. (시연 번호, 동작)

    휴지는 다룰수록 납작해져서, 낮게 집은 시연부터 쓴다. 높이가 같으면 덜 뻗어도 되는 시연을 쓴다.
    """
    error = TooFar("쓸 수 있는 시연이 없어요.")

    def cost(i: int) -> tuple[float, float]:
        d = demos[i]
        seen = d.spot if d.low_near is None else d.low_near
        return round(float(tool(d.state[d.grasp])[2, 3]), 2), abs(polar(spot)[0] - polar(seen)[0])

    for i in sorted(range(len(demos)), key=cost):
        for by in NUDGE if box is not None else (0.0,):
            try:
                to = None if box is None else np.asarray(box) + (by, 0)
                if view == "spot" and pick is None:  # 끝까지 갈 수 있는 시연을 고른다
                    level(warp(demos[i], spot, limits, to, lower=LOWER, pick=enclose(demos[i], spot)), demos[i])
                return i, warp(demos[i], spot, limits, to, lower=LOWER, view=view, pick=pick)
            except TooFar as e:
                error = e
    raise error
