"""에피소드 파일. 열 이름은 LeRobot 데이터셋과 맞췄지만, 폴더 구조와 메타데이터까지 LeRobot v3인 것은 아니다."""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .joints import NAMES


def write_episode(path: Path, episode_index: int, fps: int, state: list, action: list) -> None:
    n = len(state)
    vec = pa.list_(pa.float32(), len(NAMES))
    table = pa.table({
        "observation.state": pa.array(state, vec),
        "action": pa.array(action, vec),
        "timestamp": pa.array([i / fps for i in range(n)], pa.float32()),
        "frame_index": pa.array(range(n), pa.int64()),
        "episode_index": pa.array([episode_index] * n, pa.int64()),
    }).replace_schema_metadata({"joint_names": ",".join(NAMES), "fps": str(fps)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)  # 쓰다가 꺼져도 반쪽짜리 파일이 남지 않는다


def read_episode(path: Path) -> dict:
    t = pq.read_table(path, columns=["observation.state", "action", "timestamp"])
    return {
        "joints": NAMES,
        "state": t["observation.state"].to_pylist(),
        "action": t["action"].to_pylist(),
        "timestamp": t["timestamp"].to_pylist(),
    }
