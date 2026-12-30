"""학습, 추론, 에이전트 API."""

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from .db import Activity, Dataset, Episode, Plan, Pose, Run, TrainingJob
from .plan import Graph, PlanTask, check
from .policy import Policy
from .runtime import Conflict, Finished, RobotRuntime
from .tasks import PolicyTask
from .training import TrainingQueue

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
MIN_SECONDS = 2  # 이보다 짧은 에피소드로는 1초 앞을 배울 수 없다


class TrainIn(BaseModel):
    name: Name
    dataset_id: int
    grades: list[Literal["GOOD", "UNCERTAIN", "BAD", "NONE"]] = Field(min_length=1, max_length=4)
    steps: int = Field(3000, ge=100, le=20000)
    batch_size: int = Field(64, ge=8, le=512)
    learning_rate: float = Field(1e-3, ge=1e-5, le=1e-1)
    save_every: int = Field(1000, ge=100, le=20000)


class InferIn(BaseModel):
    job_id: int
    step: int
    seconds: float = Field(10, ge=1, le=600)
    pose_id: int | None = None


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


def ai_router(engine: Engine, robot: RobotRuntime, queue: TrainingQueue, Db, Client) -> APIRouter:
    r = APIRouter(prefix="/api")

    def job_out(j: TrainingJob) -> dict:
        def iso(t):
            return t.isoformat() + "Z" if t else None
        return {
            "id": j.id, "name": j.name, "dataset": j.dataset.name, "episodes": len(j.episode_ids), "grades": j.grades,
            "steps": j.steps, "batch_size": j.batch_size, "learning_rate": j.learning_rate,
            "save_every": j.save_every, "status": j.status, "error": j.error, "checkpoints": queue.checkpoints(j.id),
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
            job = TrainingJob(**body.model_dump(), episode_ids=chosen)
            s.add(job)
            s.add(Activity(message=f"{body.name} 학습 추가"))
            s.commit()
            return job_out(job)

    @r.post("/training", status_code=201)
    async def create_job(body: TrainIn, me: Client):
        out = await asyncio.to_thread(add_job, body)
        queue.notify()
        return out

    @r.post("/training/{job_id}/stop", status_code=204)
    async def stop_job(job_id: int, me: Client):
        if not await queue.stop(job_id):
            raise Conflict("이미 끝난 학습이에요.")

    # ---- 추론 ------------------------------------------------------
    def load_policy(job_id: int, step: int) -> Policy:
        path = queue.checkpoint_path(job_id, step)
        if not path.exists():
            raise HTTPException(404, "체크포인트를 찾을 수 없어요.")
        return Policy(path)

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

        robot.require_owner(me)
        robot.start_task(me, await asyncio.to_thread(prepare))

    @r.get("/runs")
    def runs(s: Db, kind: Literal["policy", "plan"], plan_id: int | None = None):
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
                p = get_plan(s, plan_id)
                graph = Graph.model_validate(p.graph)
                if found := problems(s, graph):
                    raise HTTPException(422, f"먼저 고칠 곳이 있어요: {found[0]['message']}")
                poses = {x.id: x.joints for x in s.scalars(select(Pose))}
                policies = {(b.data.job_id, b.data.step): load_policy(b.data.job_id, b.data.step)
                            for b in graph.blocks if b.data.type == "policy"}
                return PlanTask(p.name, p.id, graph, poses, policies)

        robot.require_owner(me)
        robot.start_task(me, await asyncio.to_thread(prepare))

    @r.post("/task/pause", status_code=204)
    async def pause(body: PauseIn, me: Client):
        robot.pause_task(me, body.on)

    return r
