"""학습, 추론, 에이전트 API."""

import asyncio
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StringConstraints, model_validator
from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from .act import ActPolicy
from .act_training import PHASES, ActTrainer
from .collect import AUTO, TRIAL, CollectTask, Eyes, load_demos
from .db import Activity, Dataset, Episode, Plan, Pose, Run, TrainingJob
from .plan import Graph, PlanTask, check
from .policy import Policy
from .runpod import RunPodError
from .runtime import Conflict, Finished, Recording, RobotRuntime
from .storage import cameras
from .tasks import PolicyTask, Task
from .training import TrainingQueue
from .warp import Demo

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
MIN_SECONDS = 2  # 이보다 짧은 에피소드로는 1초 앞을 배울 수 없다


class TrainIn(BaseModel):
    name: Name
    kind: Literal["small", "act"] = "small"
    dataset_id: int
    grades: list[Literal["GOOD", "UNCERTAIN", "BAD", "NONE"]] = Field(min_length=1, max_length=4)
    steps: int = Field(3000, ge=100, le=200_000)
    batch_size: int = Field(64, ge=2, le=512)
    learning_rate: float = Field(1e-3, ge=1e-6, le=1e-1)
    save_every: int = Field(1000, ge=100, le=200_000)
    gpu: Annotated[str, StringConstraints(max_length=80)] | None = None  # act일 때 필요
    max_hours: float = Field(2, ge=0.5, le=12)
    augment: bool = True  # act일 때: 화면을 조금씩 바꿔 가며 배운다

    @model_validator(mode="after")
    def _by_kind(self):
        if self.kind == "small" and max(self.steps, self.save_every) > 20000:
            raise ValueError("작은 모델은 20,000 step까지 학습할 수 있어요.")
        if self.kind == "act" and not self.gpu:
            raise ValueError("GPU를 골라 주세요.")
        return self


class InferIn(BaseModel):
    job_id: int
    step: int
    seconds: float = Field(10, ge=1, le=600)
    pose_id: int | None = None


class CollectIn(BaseModel):
    dataset_id: int
    job_id: int | None = None  # 없으면 시연을 옮겨서, 있으면 이 모델로 움직인다
    step: int | None = None
    seconds: float = Field(20, ge=5, le=60)
    look_only: bool = False  # 휴지 둘레에서 보기만 한다. 집거나 기록하지 않는다


class PlanIn(BaseModel):
    name: Name
    graph: Graph


class PlanEdit(PlanIn):
    version: int


class PauseIn(BaseModel):
    on: bool


def save_run(engine: Engine, f: Finished) -> None:
    label = {"completed": "완료", "stopped": "정지", "failed": "실패"}[f.status]
    with Session(engine) as s:
        s.add(Run(kind=f.task.kind, title=f.task.title, plan_id=getattr(f.task, "plan_id", None), status=f.status,
                  message=f.message, seconds=round(f.task.elapsed, 1), log=f.task.log))
        s.add(Activity(message=f"{f.task.title} 실행 {label}"))
        s.commit()


def ai_router(engine: Engine, robot: RobotRuntime, queue: TrainingQueue, act: ActTrainer, eyes: Eyes, Db, Client) -> APIRouter:
    r = APIRouter(prefix="/api")

    def job_out(j: TrainingJob) -> dict:
        def iso(t):
            return t.isoformat() + "Z" if t else None
        return {
            "id": j.id, "name": j.name, "dataset": j.dataset.name, "episodes": len(j.episode_ids),
            "first_episode": j.episode_ids[0], "grades": j.grades,
            "steps": j.steps, "batch_size": j.batch_size, "learning_rate": j.learning_rate,
            "save_every": j.save_every, "kind": j.kind,
            "remote": {**{k: j.remote.get(k) for k in ("gpu", "price", "max_hours", "model_repo", "augment")},
                       "phase": PHASES.get(j.remote.get("phase"))} if j.remote else None, "status": j.status, "error": j.error, "checkpoints": queue.checkpoints(j.id),
            "created_at": iso(j.created_at), "started_at": iso(j.started_at), "finished_at": iso(j.finished_at),
        }

    # ---- 학습 ------------------------------------------------------
    @r.get("/training")
    def jobs(s: Db):
        return [job_out(j) for j in s.scalars(select(TrainingJob).order_by(TrainingJob.id.desc()).limit(100))]

    @r.get("/training/{job_id}/metrics")
    def metrics(job_id: int):
        return queue.metrics(job_id)

    def add_job(body: TrainIn) -> dict:
        with Session(engine) as s:
            d = s.get(Dataset, body.dataset_id)
            if not d:
                raise HTTPException(404, "데이터셋을 찾을 수 없어요.")
            rows = s.scalars(select(Episode).where(Episode.dataset_id == d.id).order_by(Episode.index))
            chosen = [e.id for e in rows if (e.grade or "NONE") in body.grades and e.duration >= MIN_SECONDS]
            if not chosen:
                raise HTTPException(422, f"고른 등급에 {MIN_SECONDS}초 이상인 에피소드가 없어요.")
            if body.kind == "act":
                paths = [queue.data_dir / p for p in s.scalars(select(Episode.path).where(Episode.id.in_(chosen)))]
                if not all(p.exists() and cameras(p) for p in paths):
                    raise HTTPException(422, "ACT는 카메라 화면이 있는 에피소드로만 학습할 수 있어요.")
            remote = {"gpu": body.gpu, "max_hours": body.max_hours, "augment": body.augment} if body.kind == "act" else None
            job = TrainingJob(**body.model_dump(exclude={"gpu", "max_hours", "augment"}), episode_ids=chosen, remote=remote)
            s.add(job)
            s.add(Activity(message=f"{body.name} 학습 추가"))
            s.commit()
            return job_out(job)

    @r.post("/training", status_code=201)
    async def create_job(body: TrainIn, me: Client):
        if body.kind == "act" and (reason := await asyncio.to_thread(act.unavailable)):
            raise Conflict(reason)
        out = await asyncio.to_thread(add_job, body)
        if body.kind == "act":
            act.launch(out["id"])
        else:
            queue.notify()
        return out

    @r.get("/gpus")
    async def gpus():
        """ACT를 학습할 GPU와 시간당 가격(달러). 맡길 수 없으면 이유를 돌려준다."""
        if reason := await asyncio.to_thread(act.unavailable):
            return {"reason": reason, "gpus": []}
        try:
            return {"reason": None, "gpus": await act.runpod.gpus()}
        except RunPodError as e:
            return {"reason": str(e), "gpus": []}

    @r.post("/training/{job_id}/stop", status_code=204)
    async def stop_job(job_id: int, me: Client):
        if not await act.stop(job_id) and not await queue.stop(job_id):
            raise Conflict("이미 끝난 학습이에요.")

    # ---- 추론 ------------------------------------------------------
    def load_policy(job_id: int, step: int) -> Policy | ActPolicy:
        path = queue.checkpoint_path(job_id, step)
        if not path.exists():
            raise HTTPException(404, "체크포인트를 찾을 수 없어요.")
        try:
            return ActPolicy(path, robot.cameras) if path.is_dir() else Policy(path)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    def start(me: str, task: Task, recording: Recording | None = None) -> None:
        try:
            robot.start_task(me, task, recording)
        except Exception:
            task.close()
            raise

    @r.post("/inference/start", status_code=204)
    async def start_inference(body: InferIn, me: Client):
        def prepare() -> PolicyTask:
            with Session(engine) as s:
                job = s.get(TrainingJob, body.job_id)
                pose = s.get(Pose, body.pose_id) if body.pose_id else None
                if not job:
                    raise HTTPException(404, "학습 작업을 찾을 수 없어요.")
                if body.pose_id and not pose:
                    raise HTTPException(404, "시작 포즈를 찾을 수 없어요.")
                return PolicyTask(f"{job.name} · {body.step} step", load_policy(job.id, body.step), body.seconds,
                                  pose.joints if pose else None)

        robot.require_ready(me)
        start(me, await asyncio.to_thread(prepare))

    # ---- 자동 수집 -------------------------------------------------
    looked: dict[tuple[Path, ...], list[Demo]] = {}

    def examples(s: Session, dataset_id: int) -> tuple[Dataset, list[Demo]]:
        d = s.get(Dataset, dataset_id)
        if not d:
            raise HTTPException(404, "데이터셋을 찾을 수 없어요.")
        paths = [queue.data_dir / e.path for e in d.episodes
                 if e.grade != "BAD" and not {AUTO, TRIAL} & set(e.tags)]
        paths = tuple(p for p in paths if p.exists() and "wrist" in cameras(p))
        if paths not in looked:  # 시연의 화면을 다시 읽는 데 몇 초 걸린다
            looked.clear()
            looked[paths] = load_demos(paths, d.fps, eyes)
        return d, looked[paths]

    @r.get("/collect")
    def collect_info(dataset_id: int, s: Db):
        """본보기로 쓸 시연의 수와, 지금까지 스스로 모은 결과."""
        d, demos = examples(s, dataset_id)
        mine = {t: [e for e in d.episodes if t in e.tags] for t in (AUTO, TRIAL)}
        return {"demos": len(demos), "counts": {
            t: {"good": sum(e.grade == "GOOD" for e in es), "all": len(es)} for t, es in mine.items()}}

    @r.post("/collect/start", status_code=204)
    async def start_collect(body: CollectIn, me: Client):
        def prepare() -> tuple[CollectTask, Recording | None]:
            with Session(engine) as s:
                d, demos = examples(s, body.dataset_id)
                if not demos:
                    raise HTTPException(422, "본보기로 쓸 시연이 없어요. 손목 카메라로 집고 놓는 모습을 먼저 기록해 주세요.")
                if d.source != robot.driver.kind or d.fps != robot.fps:
                    raise Conflict("가상과 실제, 또는 fps가 다른 데이터는 한 데이터셋에 섞을 수 없어요.")
                job = s.get(TrainingJob, body.job_id) if body.job_id else None
                if body.job_id and (not job or job.kind != "act" or body.step is None):
                    raise HTTPException(404, "모델을 찾을 수 없어요.")
                if body.look_only:
                    if job:
                        raise HTTPException(422, "보기만 할 때는 모델을 고를 수 없어요.")
                    return CollectTask("보기만", robot.cameras, eyes, demos, None, look_only=True), None
                tag = TRIAL if job else AUTO
                rec = Recording(d.name, next(e.instruction for e in d.episodes), [tag] + ([job.name] if job else []),
                                phase="waiting", images={n: [] for n in robot.cameras.names}, auto=True)
                title = f"{job.name} · {body.step} step" if job else tag
                return CollectTask(title, robot.cameras, eyes, demos, rec,
                                   load_policy(job.id, body.step) if job else None, body.seconds), rec

        robot.require_ready(me)
        start(me, *await asyncio.to_thread(prepare))

    @r.get("/runs")
    def runs(s: Db, kind: Literal["policy", "plan", "collect"], plan_id: int | None = None):
        q = select(Run).where(Run.kind == kind).order_by(Run.id.desc()).limit(30)
        if plan_id is not None:
            q = q.where(Run.plan_id == plan_id)
        return [{"id": x.id, "title": x.title, "status": x.status, "message": x.message, "seconds": x.seconds,
                 "log": x.log, "created_at": x.created_at.isoformat() + "Z"} for x in s.scalars(q)]

    # ---- 에이전트 ---------------------------------------------------
    def problems(s: Session, graph: Graph) -> list[dict]:
        points = {(b.data.job_id, b.data.step) for b in graph.blocks if b.data.type == "policy"}
        ready = {(j, n) for j, n in points if j is not None and n is not None and queue.checkpoint_path(j, n).exists()}
        return check(graph, set(s.scalars(select(Pose.id))), ready)

    def plan_out(s: Session, p: Plan) -> dict:
        return {"id": p.id, "name": p.name, "version": p.version, "graph": p.graph,
                "problems": problems(s, Graph.model_validate(p.graph))}

    def get_plan(s: Session, plan_id: int) -> Plan:
        p = s.get(Plan, plan_id)
        if not p:
            raise HTTPException(404, "계획을 찾을 수 없어요.")
        return p

    def not_running(plan_id: int) -> None:
        if getattr(robot.task, "plan_id", None) == plan_id:
            raise Conflict("실행 중인 계획은 고칠 수 없어요. 끝나거나 멈춘 뒤에 고쳐 주세요.")

    def commit(s: Session) -> None:
        try:
            s.commit()
        except IntegrityError as e:
            raise HTTPException(409, "같은 이름의 계획이 있어요.") from e
        except StaleDataError as e:
            raise HTTPException(409, "다른 곳에서 먼저 저장했어요. 새로고침한 뒤 다시 고쳐 주세요.") from e

    @r.get("/plans")
    def plans(s: Db):
        return [{"id": p.id, "name": p.name, "blocks": len(p.graph["blocks"])}
                for p in s.scalars(select(Plan).order_by(Plan.id))]

    @r.get("/plans/{plan_id}")
    def plan(plan_id: int, s: Db):
        return plan_out(s, get_plan(s, plan_id))

    @r.post("/plans", status_code=201)
    def create_plan(body: PlanIn, me: Client, s: Db):
        p = Plan(name=body.name, graph=body.graph.model_dump())
        s.add(p)
        commit(s)
        return plan_out(s, p)

    @r.put("/plans/{plan_id}")
    def save_plan(plan_id: int, body: PlanEdit, me: Client, s: Db):
        not_running(plan_id)
        p = get_plan(s, plan_id)
        if p.version != body.version:
            raise HTTPException(409, "다른 곳에서 먼저 저장했어요. 새로고침한 뒤 다시 고쳐 주세요.")
        p.name, p.graph = body.name, body.graph.model_dump()
        commit(s)
        return plan_out(s, p)

    @r.delete("/plans/{plan_id}", status_code=204)
    def delete_plan(plan_id: int, me: Client, s: Db):
        not_running(plan_id)
        s.delete(get_plan(s, plan_id))
        commit(s)

    @r.post("/plans/{plan_id}/run", status_code=204)
    async def run_plan(plan_id: int, me: Client):
        def prepare() -> PlanTask:
            with Session(engine) as s:
                plan = get_plan(s, plan_id)
                graph = Graph.model_validate(plan.graph)
                if found := problems(s, graph):
                    raise HTTPException(422, f"먼저 고칠 곳이 있어요: {found[0]['message']}")
                poses = {x.id: x.joints for x in s.scalars(select(Pose))}
                policies = {}
                try:
                    for key in {(b.data.job_id, b.data.step) for b in graph.blocks if b.data.type == "policy"}:
                        policies[key] = load_policy(*key)
                except Exception:
                    for policy in policies.values():
                        policy.close()
                    raise
                return PlanTask(plan.name, plan.id, graph, poses, policies)

        robot.require_ready(me)
        start(me, await asyncio.to_thread(prepare))

    @r.post("/task/pause", status_code=204)
    async def pause(body: PauseIn, me: Client):
        robot.pause_task(me, body.on)

    return r
