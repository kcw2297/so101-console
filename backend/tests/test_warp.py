"""시연을 새 자리로 옮기는 계산. 사람이 한 것처럼 만든 시연으로 확인한다."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.joints import JOINTS
from app.kinematics import move, polar, tool
from app.warp import LEVEL_LOWER, LEVEL_ROLL, Demo, TooFar, level, moments, nearest, warp

FPS = 30
LIMITS = {j.name: (j.lower - 4, j.upper + 4) for j in JOINTS}
FOLDED, OVER, DOWN, BOX = (np.array(q, float) for q in (
    [0, -98, 97, 27, 0, 3], [2, -20, 40, 60, 0, 40], [2, 15, 30, 45, 0, 40], [4, 10, -20, 60, 0, 12]))


def make_demo(box=None) -> Demo:
    closed = DOWN.copy()
    closed[5] = 12
    keys = [(0, FOLDED), (0.5, FOLDED), (3, OVER), (5, DOWN), (5.5, DOWN), (6.2, closed), (7, closed),
            (9, BOX), (10, BOX), (10.5, BOX + [0, 0, 0, 0, 0, 30]), (12, FOLDED + [0, 0, 0, 0, 0, 37]), (14, FOLDED)]
    t = np.arange(14 * FPS) / FPS
    action = np.stack([np.interp(t, [k for k, _ in keys], [q[i] for _, q in keys]) for i in range(6)], axis=1)
    grasp, release = moments(action[:, 5], FPS)
    return Demo(Path("x"), FPS, action, action, grasp, release, tool(action[grasp])[:2, 3], box)


def test_moments():
    d = make_demo()
    assert abs(d.grasp / FPS - 6.2) < 0.25 and abs(d.release / FPS - 10) < 0.3
    with pytest.raises(ValueError, match="집었다"):
        moments(np.full(300, 20.0), FPS)


def test_move_keeps_height_and_tilt():
    at, to = tool(DOWN), tool(move(DOWN, 12, 0.03))
    assert abs(at[2, 3] - to[2, 3]) < 5e-4
    r0, a0 = polar(at[:2, 3])
    r1, a1 = polar(to[:2, 3])
    assert abs(r1 - r0 - 0.03) < 5e-4 and abs(a1 - a0 - 12) < 0.1
    assert abs(at[2, 2] - to[2, 2]) < 5e-3  # 그리퍼가 바닥을 보는 기울기


@pytest.mark.parametrize("shift", [(0.03, 0.0), (-0.03, 0.02), (0.0, -0.04), (0.02, 0.04)])
def test_grasp_moves_and_the_rest_stays(shift):
    d = make_demo()
    out = warp(d, d.spot + shift, LIMITS)
    assert np.abs(tool(out[d.grasp])[:2, 3] - d.spot - shift).max() < 1e-3
    assert np.array_equal(out[0], d.action[0]) and np.array_equal(out[d.release:], d.action[d.release:])
    assert np.array_equal(out[:, 5], d.action[:, 5])
    height = [tool(q)[2, 3] - tool(p)[2, 3] for p, q in zip(d.action, out, strict=True)]
    assert max(map(abs, height)) < 1e-3  # 어디서도 원래 시연보다 낮아지지 않는다


@pytest.mark.parametrize("to", [(0.02, 0.06), (0.0, -0.07), (-0.02, 0.03)])
def test_tissue_stays_centred_in_the_turned_hand(to):
    """끌어와 집은 시연이라 휴지가 그리퍼 끝에서 떨어져 있어도, 집게에서 본 자리는 그대로다."""
    d = make_demo()
    d = replace(d, near=d.spot + (0.015, -0.03))
    out = warp(d, d.near + to, LIMITS, view="near")

    def in_hand(q, xy):
        _, a = polar(tool(q)[:2, 3])
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        return np.array([[c, s], [-s, c]]) @ (np.asarray(xy) - tool(q)[:2, 3])

    assert np.abs(in_hand(out[d.grasp], d.near + to) - in_hand(d.action[d.grasp], d.near)).max() < 1e-3


def test_box_moves_the_drop_only():
    d = make_demo(box=np.array([0.45, 0.0]))
    out = warp(d, d.spot, LIMITS, np.array([0.45, 0.08]))
    assert np.abs(out[: d.grasp] - d.action[: d.grasp]).max() < 1e-6
    moved = tool(out[d.release])[:2, 3] - tool(d.action[d.release])[:2, 3]
    assert np.abs(moved - (0, 0.08)).max() < 1e-3
    assert np.abs(out[-1] - d.action[-1]).max() < 1e-6
    assert np.abs(np.diff(out - d.action, axis=0)).max() < 2


def test_too_far():
    d = make_demo()
    with pytest.raises(TooFar):
        warp(d, d.spot + (0.12, 0), LIMITS)
    with pytest.raises(TooFar):
        nearest([d], d.spot + (0, 0.3), LIMITS)


def test_level_turns_the_wrist_around_the_finger_tip():
    """손목만 돌고 손가락 끝은 제자리에서 조금 내려간다. 집기 전과 놓은 뒤는 그대로다."""
    d = make_demo()
    d = replace(d, low=d.grasp - 12)
    out = level(d.action, d)
    added = len(out) - len(d.action)
    assert abs(out[d.grasp + 30][4] - LEVEL_ROLL) < 0.01
    was, now = tool(d.action[d.grasp])[:3, 3], tool(out[d.grasp + 30 + 3])[:3, 3]
    assert np.abs(now - was - (0, 0, -LEVEL_LOWER)).max() < 1e-3
    assert np.array_equal(out[: d.low], d.action[: d.low]) and np.array_equal(out[d.release + added:], d.action[d.release:])
    assert np.abs(np.diff(out, axis=0))[:, :5].max() * FPS < 120
