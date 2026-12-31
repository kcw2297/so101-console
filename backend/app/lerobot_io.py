"""콘솔의 에피소드와 LeRobot v3 데이터셋을 서로 바꾼다. LeRobot이 설치된 곳에서 따로 실행한다.

    python -m app.lerobot_io import ~/datasets/so101_tissue_b1        # LeRobot으로 녹화해 둔 것을 콘솔로
    python -m app.lerobot_io export <작업 폴더>                        # 학습할 에피소드를 LeRobot으로 (학습이 부른다)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .joints import NAMES
from .storage import IMAGE, cameras, read_episode, write_episode


def features(names: list[str], shape: tuple[int, int, int]) -> dict:
    vector = {"dtype": "float32", "shape": (len(NAMES),), "names": [f"{n}.pos" for n in NAMES]}
    image = {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
    return {"action": vector, "observation.state": dict(vector)} | {IMAGE + n: dict(image) for n in names}


def decode(jpeg: bytes) -> np.ndarray:
    import cv2

    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        raise ValueError("열 수 없는 카메라 화면이 있어요.")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def export(episodes: list[dict], fps: int, repo_id: str, root: Path):
    from lerobot.datasets import LeRobotDataset

    names = cameras(Path(episodes[0]["path"]))
    if not names:
        raise ValueError("카메라 화면이 없는 에피소드로는 ACT를 학습할 수 없어요.")
    out = None
    for e in episodes:
        path = Path(e["path"])
        if cameras(path) != names:
            raise ValueError("에피소드마다 카메라 구성이 달라요.")
        i = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=30):
            for row in batch.to_pylist():
                images = {IMAGE + n: decode(row[IMAGE + n]) for n in names}
                if out is None:
                    out = LeRobotDataset.create(
                        repo_id, fps, features(names, next(iter(images.values())).shape), root=root,
                        robot_type="so_follower", streaming_encoding=True, encoder_drop_on_full=False)
                out.add_frame({**images, "task": e["task"], **{
                    k: np.array(row[k], np.float32) for k in ("observation.state", "action")}})
                i += 1
        out.save_episode()
        print(f"에피소드 {path.stem}: {i} 프레임", flush=True)
    out.finalize()
    return out


def run_export(folder: Path) -> None:
    cfg = json.loads((folder / "config.json").read_text())
    data = export(cfg["episodes"], cfg["fps"], cfg["dataset_repo"], folder / "dataset")
    data.push_to_hub(private=True, license=None)


def run_import(root: Path, name: str) -> None:
    import cv2
    from lerobot.datasets import LeRobotDataset
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from .config import Settings
    from .db import Activity, Dataset, Episode, make_engine

    cfg = Settings()
    data = LeRobotDataset(f"local/{name}", root=root, video_backend="pyav", return_uint8=True)
    if data.meta.features["action"]["names"] != [f"{n}.pos" for n in NAMES]:
        raise SystemExit("관절 구성이 SO-101과 달라요.")
    keys = [k for k in data.meta.features if k.startswith(IMAGE)]
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(cfg.db_url)
    with Session(engine) as s:
        if s.scalar(select(Dataset.id).where(Dataset.name == name)):
            raise SystemExit(f"{name} 데이터셋이 이미 있어요.")
    found: dict[int, dict] = {}
    for i in range(len(data)):
        row = data[i]
        e = found.setdefault(int(row["episode_index"]), {"task": row["task"], "state": [], "action": [],
                                                       "images": {k.removeprefix(IMAGE): [] for k in keys}})
        e["state"].append(row["observation.state"].tolist())
        e["action"].append(row["action"].tolist())
        for k in keys:
            bgr = cv2.cvtColor(row[k].permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
            e["images"][k.removeprefix(IMAGE)].append(
                cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        if i + 1 == len(data) or int(data.hf_dataset[i + 1]["episode_index"]) != int(row["episode_index"]):
            index = int(row["episode_index"])
            e["path"] = f"datasets/{name}/episode_{index:06d}.parquet"
            write_episode(cfg.data_dir / e["path"], index, data.fps, e["state"], e["action"], e.pop("images"))
            print(f"에피소드 {index}: {len(e['state'])} 프레임", flush=True)
    with Session(engine) as s:
        d = Dataset(name=name, source="real", fps=data.fps)
        d.episodes = [Episode(index=i, instruction=e["task"], tags=["가져옴"], frames=len(e["state"]),
                              duration=len(e["state"]) / data.fps, path=e["path"]) for i, e in sorted(found.items())]
        s.add_all([d, Activity(message=f"{name} 데이터셋 가져오기")])
        s.commit()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("import")
    a.add_argument("root", type=Path)
    a.add_argument("--name", help="콘솔에서 쓸 이름. 없으면 폴더 이름")
    sub.add_parser("export").add_argument("folder", type=Path)
    args = p.parse_args()
    if args.command == "import":
        run_import(args.root.expanduser(), args.name or args.root.name)
        return
    try:
        run_export(args.folder)
    except Exception as e:
        (args.folder / "error.txt").write_text(str(e) or type(e).__name__)
        print(e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
