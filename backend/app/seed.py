"""처음 켠 콘솔에 넣어 두는 예시: 가상 시연, 학습 작업, 에이전트 계획."""

from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from .db import Activity, Dataset, Episode, Plan, Pose, TrainingJob
from .joints import NAMES
from .plan import Graph
from .robot import DEMO_SEC, SimDriver
from .storage import write_episode

STEPS = 3000
READY = "준비 자세"


def simulate(start: float, seconds: float, fps: int) -> tuple[list, list]:
    """가상 리더암을 start초부터 따라가며 기록한다. 실제 시간만큼 기다리지는 않는다."""
    robot, state, action = SimDriver(), [], []
    sub = 60 // fps
    for i in range(int((start + seconds) * fps)):
        for k in range(sub):
            robot.set_target(robot.read_leader((i + k / sub) / fps))
            robot.step(1 / (fps * sub))
        if i >= start * fps:
            state.append([robot.read_position()[n] for n in NAMES])
            action.append([robot.read_target()[n] for n in NAMES])
    return state, action


def example_plan(pose_id: int, job_id: int) -> dict:
    blocks = [
        ("start", 0, 0, {"type": "start", "repeat": 2}),
        ("ready", 205, 0, {"type": "pose", "pose_id": pose_id}),
        ("pick", 410, 0, {"type": "policy", "job_id": job_id, "step": STEPS, "seconds": DEMO_SEC}),
        ("check", 615, 0, {"type": "condition", "expr": "gripper < 40"}),
        ("close", 740, 120, {"type": "gripper", "value": 10}),
        ("end", 940, 0, {"type": "end"}),
    ]
    edges = [("start", "out", "ready"), ("ready", "out", "pick"), ("pick", "out", "check"),
             ("check", "true", "end"), ("check", "false", "close"), ("close", "out", "end")]
    return Graph.model_validate({
        "blocks": [{"id": i, "x": x, "y": y, "data": d} for i, x, y, d in blocks],
        "edges": [{"source": a, "exit": x, "target": b} for a, x, b in edges],
    }).model_dump()


def seed_demo(engine: Engine, data_dir: Path, fps: int) -> None:
    with Session(engine) as s:
        if s.scalar(select(Dataset.id).limit(1)) is not None:
            return
        d = Dataset(name="example_pick_and_place", source="sim", fps=fps)
        s.add(d)
        s.flush()
        episodes = []
        for i in range(5):
            state, action = simulate(i * DEMO_SEC, DEMO_SEC, fps)
            rel = f"datasets/{d.name}/episode_{i:06d}.parquet"
            write_episode(data_dir / rel, i, fps, state, action)
            e = Episode(dataset_id=d.id, index=i, instruction="물건을 집어 상자에 넣기", tags=["예시"],
                        frames=len(state), duration=len(state) / fps, path=rel, grade="GOOD")
            s.add(e)
            episodes.append(e)
        s.flush()
        job = TrainingJob(name="예시 모델", dataset_id=d.id, episode_ids=[e.id for e in episodes], grades=["GOOD"],
                          steps=STEPS, batch_size=64, learning_rate=1e-3, save_every=1000)
        s.add(job)
        s.flush()
        pose = s.scalar(select(Pose.id).where(Pose.name == READY))
        s.add(Plan(name="집어서 넣기 두 번", graph=example_plan(pose, job.id)))
        s.add(Activity(message="예시 데이터 준비"))
        s.commit()
