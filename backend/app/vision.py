"""손목 카메라(640x480)로 바닥의 휴지와 상자가 어디 있는지, 손가락 사이에 휴지가 있는지 본다.

카메라가 그리퍼에 붙어 있어서, 관절 값을 알면 카메라의 위치와 방향도 안다. 화면 속 휴지를 지나는
시선이 바닥과 만나는 곳이 휴지 자리다. 위 카메라와 달리 카메라가 밀리거나 돌아가도 다시 맞출 필요가 없다.
"""

from collections.abc import Callable

import numpy as np

from .kinematics import tool

try:
    import cv2
except ImportError:  # 카메라가 없는 곳(가상 로봇, 온라인 데모)에는 설치하지 않는다
    cv2 = None

# 손목 카메라의 보정값. 사람이 녹화한 시연에서 바닥 무늬가 움직이는 모습으로 맞췄다.
FOCAL, K1 = 556.33, -0.1345  # 중심은 (320, 240), x_px = FOCAL * x * (1 + K1 * r2) + 320
ROTATION = (0.606552, -0.632422, 1.566908)  # 그리퍼에서 카메라로 가는 회전 벡터
SHIFT = (-0.007532, 0.02836, 0.042373)  # 미터. 카메라에서 본 점 = R @ 그리퍼에서 본 점 + SHIFT
FLOOR_Z, TISSUE_Z = -0.0025, 0.015  # 바닥 높이와, 바닥에서 휴지 가운데까지
PURPLE = (112, 85, 30), (140, 255, 255)  # 로봇 손가락의 색 (HSV)
BOX_WIDTH = 0.157  # 주황색 상자 앞면의 너비 (m)
BOX_MAX_LIFT = -65.0  # 어깨가 이보다 접혀 있어야 상자를 본다 (도)
MIN_STEP, MIN_EDGE = 60, 0.78  # 휴지의 테두리는 바닥에 비친 빛보다 뚜렷하다
# 집게를 가까이 대면 그늘이 져서 휴지가 어둡고 테두리도 흐리다. 방금 본 자리에서 NEAR 안에 있는 것만 볼 때는
# 기준을 낮추고, 바닥의 밝기(보통 FLOOR_LIGHT)에 맞춰 더 낮추거나 높인다.
NEAR, NEAR_LEVEL, NEAR_STEP, FLOOR_LIGHT = 0.03, 130, 55, 145


def _whiteness(img: np.ndarray, blueness: float = 1.5) -> np.ndarray:
    """휴지는 푸른 흰색, 바닥에 비친 빛은 회색, 나무 바닥은 갈색이다."""
    blue = img[:, :, 0].astype(np.float32) - img[:, :, 2]
    return img.max(2).astype(np.float32) + blueness * np.clip(blue, -40, 40)


def find_tissue(bgr: np.ndarray) -> tuple[float, float] | None:
    """바닥에 놓인 휴지의 가운데 픽셀."""
    hull = tissue_outline(bgr)
    return None if hull is None else _middle(hull)


def _middle(hull: np.ndarray) -> tuple[float, float]:
    m = cv2.moments(hull)
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def tissue_outline(bgr: np.ndarray, close: Callable[[tuple[float, float]], bool] | None = None) -> np.ndarray | None:
    """바닥에 놓인 휴지의 테두리 픽셀 (n, 2). 비친 빛에 붙어 한 덩어리로 보이면 푸른 정도를 더 크게 봐서 떼어 낸다.

    close를 주면 가운데 픽셀이 거기에 맞는 것만 낮은 기준으로 본다.
    """
    small = cv2.GaussianBlur(cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA), (3, 3), 0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    finger = cv2.morphologyEx(cv2.inRange(hsv, *PURPLE), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    finger = cv2.dilate(finger, np.ones((7, 7), np.uint8))
    orange = cv2.dilate(cv2.inRange(hsv, (3, 150, 60), (18, 255, 255)), np.ones((9, 9), np.uint8))
    lowest, min_step = 180.0, float(MIN_STEP)
    if close is not None:
        floor = small.max(2)[(finger == 0) & (orange == 0)]
        light = float(np.clip(np.median(floor) / FLOOR_LIGHT, 0.5, 1.1)) if len(floor) else 1.0
        lowest, min_step = NEAR_LEVEL * light, NEAR_STEP * light
    best, best_score = None, 0.0
    for blueness, more, top in ((1.5, 0, 300), (3.0, 40, 370)):
        white = _whiteness(small, blueness)
        for level in range(int(np.ceil((lowest + more) / 10)) * 10, top, 10):
            m = ((white > level) & (finger == 0)).astype(np.uint8) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                area, hull = cv2.contourArea(c), cv2.convexHull(c)
                if not 400 <= area <= 24000 or area / max(cv2.contourArea(hull), 1) < 0.7:
                    continue
                if close is not None and not close(_middle(2 * hull.astype(np.float32))):
                    continue
                # 테두리를 따라가며 바로 안쪽이 바로 바깥쪽보다 얼마나 밝은지 본다
                p = c[:, 0].astype(np.float32)
                k = min(9, len(p) // 4)
                t = np.roll(p, -k, 0) - np.roll(p, k, 0)
                normal = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1)[:, None]
                if cv2.contourArea(c, oriented=True) < 0:
                    normal = -normal
                out, ins = np.round(p + 6 * normal).astype(int), np.round(p - 5 * normal).astype(int)
                inside = ((out >= 1) & (out < (319, 239)) & (ins >= 0) & (ins < (320, 240))).all(1)
                out, ins = out[inside], ins[inside]
                clear = finger[out[:, 1], out[:, 0]] == 0
                if clear.sum() / len(p) < 0.3:
                    continue
                d = white[ins[clear][:, 1], ins[clear][:, 0]] - white[out[clear][:, 1], out[clear][:, 0]]
                step, edge = float(np.median(d)), float((d > 25).mean())
                in_box = (orange[out[:, 1], out[:, 0]] > 0).mean() > 0.12
                if step < min_step or edge < MIN_EDGE or in_box:
                    continue
                score = min(step, 100) * edge * area**0.25
                if score > best_score:
                    best, best_score = 2 * hull[:, 0].astype(np.float32), score
        if best is not None:
            break
    return best


def find_box(bgr: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """주황색 앞면이 바닥과 만나는 모서리의 왼쪽 끝과 오른쪽 끝 픽셀."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    face = cv2.inRange(hsv, (0, 110, 58), (15, 230, 160)) | cv2.inRange(hsv, (175, 110, 58), (180, 230, 160))
    face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(face)
    if n < 2:
        return None
    i = 1 + int(stats[1:, 4].argmax())
    x0, y0, w, h, area = (int(v) for v in stats[i])
    if area < 6000 or w < 150 or y0 + h > 380:
        return None
    # 앞면 바로 아래에는 밝은 단면이 있고, 그 아래 바닥에 닿는 곳이 가장 어둡다
    value = cv2.blur(hsv[:, :, 2], (9, 3)).astype(np.float32)
    points = []
    for x in range(x0 + 6, x0 + w - 6, 4):
        rows = np.flatnonzero(labels[:, x] == i)
        if len(rows) < 12:
            continue
        a, b = max(rows[-1] - 45, rows[0] + 8), min(rows[-1] + 45, 470)
        y = a + int(value[a:b, x].argmin())
        if value[y, x] < 0.8 * np.median(value[rows, x]) and a < y < b - 1:
            points.append((x, y))
    if len(points) < 20:
        return None
    xs, ys = np.array(points, float).T
    rng, best = np.random.default_rng(0), np.zeros(len(xs), bool)
    for _ in range(150):  # 벗어난 점을 빼고 직선을 맞춘다 (RANSAC)
        j, k = rng.choice(len(xs), 2, replace=False)
        if abs(xs[j] - xs[k]) >= 40:
            on_line = np.abs(ys - ys[j] - (ys[k] - ys[j]) / (xs[k] - xs[j]) * (xs - xs[j])) < 5
            best = on_line if on_line.sum() > best.sum() else best
    if best.mean() < 0.5 or np.ptp(xs[best]) < 110:
        return None
    slope, c = np.polyfit(xs[best], ys[best], 1)
    if abs(slope) > 0.7:
        return None
    return (float(x0), slope * x0 + c), (float(x0 + w), slope * (x0 + w) + c)


def on_floor(pixel: tuple[float, float], q: np.ndarray, height: float) -> np.ndarray | None:
    """관절 값이 q일 때 그 픽셀에 보이는, 바닥에서 height 위에 있는 점의 (x, y). 로봇 받침 기준 미터."""
    at, r = tool(np.asarray(q, float)), cv2.Rodrigues(np.array(ROTATION))[0]
    a = (np.array(pixel) - (320, 240)) / FOCAL
    u = a.copy()
    for _ in range(12):  # 렌즈가 휘어 보이게 한 만큼 되돌린다
        u = a / (1 + K1 * min(float(u @ u), 1.5))
    eye = at[:3, :3] @ (r.T @ -np.array(SHIFT)) + at[:3, 3]
    ray = at[:3, :3] @ (r.T @ np.array([*u, 1.0]))
    if ray[2] > -0.05:  # 거의 수평이거나 위를 보고 있다
        return None
    return (eye + (FLOOR_Z + height - eye[2]) / ray[2] * ray)[:2]


class Vision:
    """멈춰 있을 때 본다. 화면은 관절 값보다 0.04초쯤 늦다."""

    @staticmethod
    def _open(jpeg: bytes) -> np.ndarray | None:
        if cv2 is None:
            return None
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return img if img is not None and img.shape[:2] == (480, 640) else None

    @staticmethod
    def _hull(img: np.ndarray, q: np.ndarray, near: np.ndarray | None) -> np.ndarray | None:
        if near is None:
            return tissue_outline(img)

        def close(pixel: tuple[float, float]) -> bool:
            at = on_floor(pixel, q, TISSUE_Z)
            return at is not None and float(np.linalg.norm(at - near)) < NEAR

        return tissue_outline(img, close)

    def locate(self, jpeg: bytes, q: np.ndarray, near: np.ndarray | None = None) -> np.ndarray | None:
        """휴지의 가운데가 놓인 바닥 자리. 방금 본 자리(near)를 주면 그 둘레에서만, 어두워도 찾는다."""
        img = self._open(jpeg)
        hull = self._hull(img, q, near) if img is not None else None
        xy = on_floor(_middle(hull), q, TISSUE_Z) if hull is not None else None
        return xy if xy is not None and 0.15 < xy[0] < 0.45 and abs(xy[1]) < 0.25 else None

    def outline(
        self, jpeg: bytes, q: np.ndarray, near: np.ndarray | None = None) -> tuple[np.ndarray, float] | None:
        """휴지 테두리의 가운데가 놓인 바닥 자리와, 테두리의 바닥 넓이 (m²)."""
        img = self._open(jpeg)
        hull = self._hull(img, q, near) if img is not None else None
        at = on_floor(_middle(hull), q, TISSUE_Z) if hull is not None else None
        if at is None:
            return None
        edge = [xy for p in hull if (xy := on_floor((float(p[0]), float(p[1])), q, TISSUE_Z)) is not None]
        return at, float(cv2.contourArea(np.array(edge, np.float32))) if len(edge) > 2 else 0.0

    def locate_box(self, jpeg: bytes, q: np.ndarray) -> np.ndarray | None:
        """상자 앞면 아래 모서리의 가운데. 팔을 뻗으면 잘못 볼 때가 많아 접혀 있을 때만 본다."""
        img = self._open(jpeg) if q[1] < BOX_MAX_LIFT else None
        edge = find_box(img) if img is not None else None
        if edge is None:
            return None
        ends = [on_floor(p, q, 0.0) for p in edge]
        if ends[0] is None or ends[1] is None:
            return None
        left, right = ends
        cut = [edge[0][0] < 4, edge[1][0] > 636]  # 화면 밖으로 잘린 끝
        width = float(np.hypot(*(left - right)))
        if all(cut) or width > 0.2 or (not any(cut) and width < 0.125):  # 앞면만 본 것이 아니다
            return None
        half = (left - right) / width * BOX_WIDTH / 2
        xy = right + half if cut[0] else left - half if cut[1] else (left + right) / 2
        return xy if 0.3 < xy[0] < 0.7 and abs(xy[1]) < 0.35 else None

    def held(self, jpeg: bytes) -> bool:
        """깊이 쥐면 휴지가 고정된 손가락 끝의 보라색을 가리고, 끝만 물면 두 손가락 바로 앞이 희게 보인다.

        빈손이어도 흰 상자나 바닥의 휴지 위에서는 앞이 희다. 그래서 들어 올리는 동안 이어지는지는 Judge가 본다.
        """
        img = self._open(jpeg)
        if img is None:
            return False
        hsv = cv2.cvtColor(cv2.GaussianBlur(img[320:384, 192:256], (5, 5), 0), cv2.COLOR_BGR2HSV)
        purple = cv2.inRange(hsv, *PURPLE)[20:50, 18:48]
        ahead = _whiteness(cv2.GaussianBlur(img[240:320, 200:300], (5, 5), 0)) > 200
        return bool((purple > 0).mean() < 0.85 or ahead.mean() > 0.75)
