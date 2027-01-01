"""에피소드 파일: 에피소드 하나가 Parquet 하나. 관절 값과 카메라 화면(JPEG)을 프레임마다 한 줄에 담는다.

열 이름은 LeRobot과 같다. 검수에서 고른 에피소드만 모아 LeRobot v3로 바꾸는 일은 lerobot_io.py가 한다.
"""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .joints import NAMES

IMAGE = "observation.images."
GROUP = 30  # 화면 한 장을 볼 때 이만큼만 읽는다


def write_episode(path: Path, episode_index: int, fps: int, state: list, action: list,
                  images: dict[str, list[bytes]] | None = None) -> None:
    n = len(state)
    vec = pa.list_(pa.float32(), len(NAMES))
    table = pa.table({
        "observation.state": pa.array(state, vec),
        "action": pa.array(action, vec),
        "timestamp": pa.array([i / fps for i in range(n)], pa.float32()),
        "frame_index": pa.array(range(n), pa.int64()),
        "episode_index": pa.array([episode_index] * n, pa.int64()),
        **{IMAGE + name: pa.array(shots, pa.large_binary()) for name, shots in (images or {}).items()},
    }).replace_schema_metadata({"joint_names": ",".join(NAMES), "fps": str(fps)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    plain = [c for c in table.column_names if not c.startswith(IMAGE)]
    pq.write_table(table, tmp, row_group_size=GROUP if images else None, use_dictionary=plain, write_statistics=plain,
                   compression={c: "snappy" if c in plain else "none" for c in table.column_names})
    os.replace(tmp, path)  # 쓰다가 꺼져도 반쪽짜리 파일이 남지 않는다


def cameras(path: Path) -> list[str]:
    return [c.removeprefix(IMAGE) for c in pq.read_schema(path).names if c.startswith(IMAGE)]


def read_episode(path: Path) -> dict:
    t = pq.read_table(path, columns=["observation.state", "action", "timestamp"])
    return {
        "joints": NAMES,
        "cameras": cameras(path),
        "state": t["observation.state"].to_pylist(),
        "action": t["action"].to_pylist(),
        "timestamp": t["timestamp"].to_pylist(),
    }


def read_image(path: Path, camera: str, index: int) -> bytes | None:
    f = pq.ParquetFile(path)
    if IMAGE + camera not in f.schema_arrow.names or not 0 <= index < f.metadata.num_rows:
        return None
    return f.read_row_group(index // GROUP, columns=[IMAGE + camera])[0][index % GROUP].as_py()
