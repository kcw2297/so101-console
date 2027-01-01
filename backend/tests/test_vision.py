"""손목 카메라로 휴지 자리와 잡았는지를 보는 계산. 화면은 그려서 만든다."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.kinematics import tool  # noqa: E402
from app.vision import FLOOR_Z, FOCAL, K1, ROTATION, SHIFT, TISSUE_Z, Vision, find_tissue, on_floor  # noqa: E402

WOOD, WHITE, PURPLE = (105, 135, 155), (250, 240, 235), (170, 60, 110)
READY = np.array([0.0, -60.0, 60.0, 27.0, 0.0, 10.0])


def jpeg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def project(point, q):
    """on_floor의 반대: 로봇 기준의 점이 화면 어디에 보이는지."""
    at, r = tool(q), cv2.Rodrigues(np.array(ROTATION))[0]
    c = r @ (at[:3, :3].T @ (np.asarray(point) - at[:3, 3])) + np.array(SHIFT)
    u = c[:2] / c[2]
    return FOCAL * u * (1 + K1 * float(u @ u)) + (320, 240)


def floor(tissue=None):
    img = np.full((480, 640, 3), WOOD, np.uint8)
    if tissue is not None:
        cv2.ellipse(img, tuple(int(v) for v in tissue), (60, 45), 0, 0, 360, WHITE, -1)
    return img


def test_pixel_to_floor_and_back():
    pixel = np.array([330.0, 250.0])
    xy = on_floor(tuple(pixel), READY, TISSUE_Z)
    assert xy is not None
    assert np.abs(project([*xy, FLOOR_Z + TISSUE_Z], READY) - pixel).max() < 0.5


def test_finds_the_tissue_and_nothing_on_an_empty_floor():
    assert np.abs(np.array(find_tissue(floor((300, 200)))) - (300, 200)).max() < 4
    assert find_tissue(floor()) is None
    assert Vision().locate(jpeg(floor()), READY) is None
    assert Vision().locate(b"broken", READY) is None


@pytest.mark.parametrize("light", [0.6, 0.8, 1.0])
def test_finds_a_shaded_tissue_only_where_it_was_just_seen(light):
    """집게 그늘에서 어둡고 흐린 휴지는 방금 본 자리 둘레에서만 찾고, 바닥의 밝기가 달라져도 찾는다."""
    shaded = floor()
    cv2.ellipse(shaded, (300, 200), (110, 85), 0, 0, 360, (170, 163, 160), -1)
    shaded = jpeg((cv2.GaussianBlur(shaded, (41, 41), 0) * light).astype(np.uint8))
    at = on_floor((300, 200), READY, TISSUE_Z)
    assert Vision().locate(shaded, READY) is None
    assert np.linalg.norm(Vision().locate(shaded, READY, at + (0.01, 0)) - at) < 0.004
    assert np.linalg.norm(Vision().outline(shaded, READY, at)[0] - at) < 0.004
    assert Vision().locate(shaded, READY, at + (0.05, 0)) is None
    assert Vision().locate(jpeg((floor() * light).astype(np.uint8)), READY, at) is None


def test_finds_the_front_of_the_box():
    q = np.array([-7.0, -98.0, 85.0, 20.0, -6.0, 2.0])
    middle, half = np.array([0.44, 0.03]), np.array([0.0, 0.157 / 2])
    left, right = (project([*(middle + s * half), FLOOR_Z], q) for s in (1, -1))
    img, up = floor(), np.array([0, -70])
    cv2.fillPoly(img, [np.array([left, right, right + up, left + up], np.int32)], (30, 70, 140))
    cv2.line(img, *(tuple(int(v) for v in p) for p in (left, right)), (15, 20, 25), 6)
    seen = Vision().locate_box(jpeg(img), q)
    assert seen is not None and np.abs(seen - middle).max() < 0.012, (seen, left, right)
    assert Vision().locate_box(jpeg(floor()), q) is None


def test_held_when_the_finger_tip_is_covered():
    empty = floor()
    empty[320:384, 192:256] = PURPLE
    held = empty.copy()
    held[330:384, 192:256] = WHITE
    assert not Vision().held(jpeg(empty))
    assert Vision().held(jpeg(held))
    tip = empty.copy()  # 끝만 물어서 손가락의 보라색이 그대로 보인다
    tip[230:320, 190:310] = WHITE
    assert Vision().held(jpeg(tip))
