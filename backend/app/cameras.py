"""카메라. USB 카메라가 이미 JPEG로 보내는 화면을 풀지 않고 그대로 저장하고 전달한다.

풀었다가 다시 압축하는 일이 없어 Jetson의 CPU를 거의 쓰지 않는다. 화면을 푸는 것은
모델이 볼 때와 학습용 영상으로 바꿀 때뿐이고, 둘 다 다른 프로세스에서 한다.
"""

import logging
import os
import threading
import time

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FPS = 640, 480, 30
STALE_SEC = 0.3

# 많은 USB 카메라가 용량을 아끼려고 빼고 보내는 표준 허프만 표(JPEG 규격 부록 K). 없으면 브라우저가 화면을 못 연다.
_DC = [([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bytes(range(12))),
       ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], bytes(range(12)))]
_AC = [([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D], bytes.fromhex(
    "01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738"
    "393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5"
    "a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa")),
       ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], bytes.fromhex(
    "000102031104052131061241510761711322328108144291a1b1c109233352f0156272d10a162434e125f11718191a262728292a353637"
    "38393a434445464748494a535455565758595a636465666768696a737475767778797a82838485868788898a92939495969798999aa2a3"
    "a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa"))]
_TABLES = b"".join(bytes([kind << 4 | i]) + bytes(sizes) + values
                   for kind, tables in ((0, _DC), (1, _AC)) for i, (sizes, values) in enumerate(tables))
DHT = b"\xff\xc4" + (len(_TABLES) + 2).to_bytes(2, "big") + _TABLES


def clean_jpeg(data: bytes) -> bytes | None:
    """카메라가 보낸 그대로의 JPEG를 어디서나 열리게 다듬는다. 깨진 화면이면 None."""
    end = data.rfind(b"\xff\xd9")
    scan = data.find(b"\xff\xda")
    if not data.startswith(b"\xff\xd8") or end < 0 or scan < 0:
        return None
    data = data[:end + 2]  # 버퍼 뒤쪽의 남은 자리를 자른다
    return data if b"\xff\xc4" in data[:scan] else data[:scan] + DHT + data[scan:]


class Cameras:
    """이름마다 가장 최근 화면 한 장을 들고 있다."""

    def __init__(self, paths: dict[str, str]) -> None:
        self.paths = paths
        self.names = list(paths)
        self._latest: dict[str, tuple[float, bytes]] = {}
        self._quit = threading.Event()
        self._threads: list[threading.Thread] = []

    def open(self) -> None:
        self._threads = [threading.Thread(target=self._read, args=i, name=f"camera-{i[0]}", daemon=True)
                         for i in self.paths.items()]
        for t in self._threads:
            t.start()

    def close(self) -> None:
        self._quit.set()
        for t in self._threads:
            t.join(3)

    def latest(self, name: str) -> bytes | None:
        """지금 화면. 카메라가 멈춰 있으면 옛 화면을 주지 않고 None."""
        at, jpeg = self._latest.get(name, (0.0, b""))
        return jpeg if jpeg and time.monotonic() - at < STALE_SEC else None

    def all(self) -> dict[str, bytes] | None:
        """모든 카메라의 지금 화면. 하나라도 멈춰 있으면 None."""
        shots = {n: self.latest(n) for n in self.names}
        return shots if all(shots.values()) else None

    def _read(self, name: str, path: str) -> None:
        import cv2

        warned = False
        while not self._quit.is_set():
            cap = cv2.VideoCapture(os.path.realpath(path), cv2.CAP_V4L2)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, FPS)
                cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # JPEG를 풀지 말고 그대로 달라는 뜻
                while not self._quit.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if jpeg := clean_jpeg(frame.tobytes()):
                        self._latest[name] = (time.monotonic(), jpeg)
                        warned = False
            finally:
                cap.release()
            if not warned:
                log.warning("camera %s: no picture from %s", name, path)
                warned = True
            self._quit.wait(1)
