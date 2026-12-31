import asyncio
import hmac
import logging
import shutil
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import unquote

import psutil
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .act_training import ActTrainer
from .ai import ai_router, save_run
from .collect import Eyes
from .cameras import Cameras
from .config import Settings
from .db import Activity, Dataset, Episode, Pose, make_engine
from .joints import JOINTS, validate_pose
from .robot import HOME, Refused, RobotDriver, SimDriver
from .runtime import Conflict, Finished, Recording, RobotRuntime
from .seed import READY, seed_demo
from .storage import read_episode, read_image, write_episode
from .training import TrainingQueue
from .vision import Vision

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # 학습을 지켜보는 동안 20초마다 찍힌다
log = logging.getLogger(__name__)

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
# 폴더 이름으로도 쓰이므로 경로가 될 수 있는 글자는 받지 않는다.
DatasetName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Tags = Annotated[list[Name], Field(max_length=20)]


class ClaimIn(BaseModel):
    name: Name


class PoseIn(BaseModel):
    joints: dict[str, float]


class SavePoseIn(PoseIn):
    name: Name


class TeleopIn(BaseModel):
    on: bool


class RecordIn(BaseModel):
    dataset: DatasetName
    instruction: Text
    tags: Tags = []


class EpisodeIn(BaseModel):
    instruction: Text | None = None
    tags: Tags | None = None


class ReviewIn(BaseModel):
    grade: Literal["GOOD", "UNCERTAIN", "BAD"]
    reason: str | None = Field(None, max_length=500)


def make_driver(cfg: Settings) -> RobotDriver:
    if cfg.robot_driver == "sim":
        return SimDriver()
    from .hardware import HardwareConfig, HardwareDriver

    return HardwareDriver(HardwareConfig(
        follower_port=cfg.follower_port, leader_port=cfg.leader_port, follower_id=cfg.follower_id,
        leader_id=cfg.leader_id, pan_limit=cfg.pan_limit, fast=cfg.fast_speed, gripper_gain=cfg.gripper_gain))


class PowerIn(BaseModel):
    on: bool
    now: bool = False


def create_app(settings: Settings | None = None, driver: RobotDriver | None = None,
               cameras: Cameras | None = None, act: ActTrainer | None = None, eyes: Eyes | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(cfg.db_url)
    robot = RobotRuntime(driver or make_driver(cfg), cfg.record_fps, cfg.control_lease_sec,
                         cameras=cameras or Cameras(cfg.cameras))
    queue = TrainingQueue(engine, cfg.data_dir)
    act = act or ActTrainer(engine, cfg.data_dir, cfg.runpod_api_key and cfg.runpod_api_key.get_secret_value())
    saving: set[asyncio.Task] = set()  # 참조를 들고 있지 않으면 저장이 끝나기 전에 사라질 수 있다

    def on_finished(f: Finished) -> None:
        async def save():
            try:
                await asyncio.to_thread(save_run, engine, f)
                if f.recording and f.status == "completed" and f.recording.state:
                    await asyncio.to_thread(persist, f.recording)
            except Exception:
                log.exception("saving run failed: %s %s", f.task.title, f.status)

        t = asyncio.get_running_loop().create_task(save())
        saving.add(t)
        t.add_done_callback(saving.discard)

    robot.on_finished = on_finished

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with Session(engine) as s:
            # 실제 로봇의 준비 자세는 주변에 무엇이 있는지 아는 사람이 직접 저장해야 한다.
            if robot.driver.kind == "sim" and not s.scalar(select(Pose).where(Pose.name == READY)):
                s.add(Pose(name=READY, joints=HOME))
                s.commit()
        if cfg.seed_demo and robot.driver.kind == "sim":
            seed_demo(engine, cfg.data_dir, cfg.record_fps)
        robot.cameras.open()
        await asyncio.to_thread(robot.driver.open)
        loops = [asyncio.create_task(robot.run()), asyncio.create_task(queue.run())]
        act.start()
        yield
        await robot.shutdown()
        await act.close()
        for t in loops:
            t.cancel()
        await asyncio.gather(*loops, *saving, return_exceptions=True)
        engine.dispose()

    app = FastAPI(title="SO-101 Console", version="0.3.0", lifespan=lifespan)
    app.state.robot = robot

    @app.exception_handler(Conflict)
    @app.exception_handler(Refused)
    async def _conflict(_: Request, e: Exception):
        return JSONResponse({"detail": str(e)}, status_code=409)

    def allowed(request: Request) -> bool:
        if cfg.access_code is None:
            return True
        given = unquote(request.headers.get("x-access-code", ""))  # 헤더에는 영문만 실을 수 있어 인코딩해 받는다
        return hmac.compare_digest(given.encode(), cfg.access_code.encode())

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        # 새 API를 더해도 빠뜨리지 않도록, 읽기가 아닌 요청은 모두 여기서 막는다.
        if request.method not in ("GET", "HEAD") and not allowed(request):
            return JSONResponse({"detail": "보기 전용이에요. 접속 코드를 넣으면 조작할 수 있어요."}, status_code=403)
        return await call_next(request)

    @app.get("/api/access")
    async def access(request: Request):
        return {"required": cfg.access_code is not None, "granted": allowed(request)}

    def db():
        with Session(engine) as s:
            yield s

    def client(x_client_id: Annotated[str, Header(min_length=8, max_length=64)]) -> str:
        return x_client_id

    Db = Annotated[Session, Depends(db)]
    Client = Annotated[str, Depends(client)]

    def note(s: Session, message: str) -> None:
        s.add(Activity(message=message))

    # ---- 로봇 (async: 이벤트 루프에서만 상태를 바꾼다) ----------------
    @app.get("/api/robot")
    async def robot_info():
        limits = robot.driver.limits()
        return {
            "name": cfg.robot_name or ("SO-101 (가상)" if robot.driver.kind == "sim" else "SO-101"), "kind": robot.driver.kind, "needs_power": robot.driver.needs_power,
            "cameras": robot.cameras.names, "fps": cfg.record_fps, "notice": cfg.notice,
            "joints": [{"name": j.name, "label": j.label, "lower": limits[j.name][0], "upper": limits[j.name][1],
                        "unit": j.unit} for j in JOINTS],
        }

    @app.post("/api/robot/claim", status_code=204)
    async def claim(body: ClaimIn, me: Client):
        robot.claim(me, body.name)

    @app.post("/api/robot/release", status_code=204)
    async def release(me: Client):
        robot.release(me)

    @app.post("/api/robot/stop", status_code=204)
    async def stop(me: Client):
        robot.stop()

    @app.post("/api/robot/pose", status_code=204)
    async def run_pose(body: PoseIn, me: Client):
        try:
            robot.run_pose(me, body.joints)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/api/robot/teleop", status_code=204)
    async def teleop(body: TeleopIn, me: Client):
        robot.set_teleop(me, body.on)

    @app.post("/api/robot/power", status_code=204)
    async def power(body: PowerIn, me: Client):
        await robot.set_power(me, body.on, body.now)

    @app.post("/api/robot/recover", status_code=204)
    async def recover(me: Client):
        robot.recover(me)

    # ---- 카메라 ----------------------------------------------------
    def private(request: Request) -> None:
        """로봇이 있는 방이 보이므로, 조작 상태와 달리 보는 데에도 접속 코드가 필요하다."""
        if not allowed(request):
            raise HTTPException(403, "카메라 화면을 보려면 접속 코드가 필요해요.")

    def picture(jpeg: bytes | None) -> Response:
        if jpeg is None:
            raise HTTPException(404, "카메라 화면이 없어요.")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/cameras/{name}", dependencies=[Depends(private)])
    async def camera(name: str):
        # 화면이 한 장을 받은 뒤에 다음 장을 달라고 하므로, 느린 연결에서는 저절로 뜸해진다.
        return picture(robot.cameras.latest(name))

    @app.get("/api/episodes/{episode_id}/images/{name}/{index}", dependencies=[Depends(private)])
    def episode_image(episode_id: int, name: str, index: int, s: Db):
        path = cfg.data_dir / get_episode(s, episode_id).path
        return picture(read_image(path, name, index) if path.exists() else None)

    # ---- 저장된 포즈 ------------------------------------------------
    @app.get("/api/poses")
    def poses(s: Db):
        return [{"id": p.id, "name": p.name, "joints": p.joints} for p in s.scalars(select(Pose).order_by(Pose.id))]

    @app.post("/api/poses", status_code=201)
    def save_pose(body: SavePoseIn, me: Client, s: Db):
        if set(body.joints) != {j.name for j in JOINTS}:
            raise HTTPException(422, "모든 관절 값이 필요해요.")
        try:
            validate_pose(body.joints, robot.driver.limits())
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        p = Pose(name=body.name, joints=body.joints)
        s.add(p)
        try:
            s.commit()
        except IntegrityError as e:
            raise HTTPException(409, "같은 이름의 포즈가 있어요.") from e
        return {"id": p.id, "name": p.name, "joints": p.joints}

    @app.delete("/api/poses/{pose_id}", status_code=204)
    def delete_pose(pose_id: int, me: Client, s: Db):
        p = s.get(Pose, pose_id)
        if not p:
            raise HTTPException(404, "포즈를 찾을 수 없어요.")
        s.delete(p)
        s.commit()

    # ---- 기록 ------------------------------------------------------
    def check_dataset(name: str) -> None:
        with Session(engine) as s:
            d = s.scalar(select(Dataset).where(Dataset.name == name))
            if d and (d.source != robot.driver.kind or d.fps != cfg.record_fps):
                raise Conflict("가상과 실제, 또는 fps가 다른 데이터는 한 데이터셋에 섞을 수 없어요.")

    @app.post("/api/record/start", status_code=204)
    async def record_start(body: RecordIn, me: Client):
        await asyncio.to_thread(check_dataset, body.dataset)
        robot.start_recording(me, body.dataset, body.instruction, body.tags)

    @app.post("/api/record/finish", status_code=204)
    async def record_finish(me: Client):
        robot.finish_recording(me)

    @app.post("/api/record/discard", status_code=204)
    async def record_discard(me: Client):
        robot.discard_recording(me)

    def persist(rec: Recording) -> dict:
        with Session(engine) as s:
            d = s.scalar(select(Dataset).where(Dataset.name == rec.dataset))
            if d is None:
                d = Dataset(name=rec.dataset, source=robot.driver.kind, fps=cfg.record_fps)
                s.add(d)
                s.flush()
            last = s.scalar(select(func.max(Episode.index)).where(Episode.dataset_id == d.id))
            index = 0 if last is None else last + 1
            rel = f"datasets/{d.name}/episode_{index:06d}.parquet"
            write_episode(cfg.data_dir / rel, index, d.fps, rec.state, rec.action, rec.images)
            e = Episode(dataset_id=d.id, index=index, instruction=rec.instruction, tags=rec.tags, grade=rec.grade, reason=rec.reason,
                        frames=len(rec.state), duration=len(rec.state) / d.fps, path=rel)
            s.add(e)
            note(s, f"{d.name} #{index} 에피소드 저장")
            s.commit()
            return {"id": e.id, "dataset_id": d.id, "index": index}

    @app.post("/api/record/save", status_code=201)
    async def record_save(me: Client):
        rec = robot.reviewed_recording(me)
        if not rec.state:
            raise Conflict("기록된 프레임이 없어요. 버리고 다시 기록해 주세요.")
        rec.phase = "saving"  # 저장 버튼을 두 번 눌러도 한 번만 저장된다
        try:
            saved = await asyncio.to_thread(persist, rec)
        except Exception:
            rec.phase = "review"  # 기록은 그대로 두고 다시 저장할 수 있게
            log.exception("saving episode failed")
            raise HTTPException(500, "저장하지 못했어요. 기록은 남아 있으니 다시 시도해 주세요.") from None
        robot.recording = None
        return saved

    # ---- 데이터셋과 검수 ---------------------------------------------
    def episode_out(e: Episode) -> dict:
        return {
            "id": e.id, "dataset_id": e.dataset_id, "index": e.index, "instruction": e.instruction,
            "tags": e.tags, "frames": e.frames, "duration": e.duration, "grade": e.grade,
            "reason": e.reason, "created_at": e.created_at.isoformat() + "Z",
        }

    def get_episode(s: Session, episode_id: int) -> Episode:
        e = s.get(Episode, episode_id)
        if not e:
            raise HTTPException(404, "에피소드를 찾을 수 없어요.")
        return e

    @app.get("/api/datasets")
    def datasets(s: Db):
        rows = s.execute(
            select(Dataset, func.count(Episode.id), func.coalesce(func.sum(Episode.duration), 0),
                   func.count(Episode.grade))
            .outerjoin(Episode).group_by(Dataset.id).order_by(Dataset.id.desc())
        )
        return [{"id": d.id, "name": d.name, "source": d.source, "fps": d.fps,
                 "episodes": n, "duration": float(sec), "reviewed": reviewed} for d, n, sec, reviewed in rows]

    @app.get("/api/datasets/{dataset_id}/episodes")
    def episodes(dataset_id: int, s: Db):
        d = s.get(Dataset, dataset_id)
        if not d:
            raise HTTPException(404, "데이터셋을 찾을 수 없어요.")
        return [episode_out(e) for e in d.episodes]

    @app.get("/api/episodes/{episode_id}/frames")
    def frames(episode_id: int, s: Db):
        path = cfg.data_dir / get_episode(s, episode_id).path
        if not path.exists():
            raise HTTPException(404, "에피소드 파일이 없어요.")
        return read_episode(path)

    @app.patch("/api/episodes/{episode_id}")
    def edit_episode(episode_id: int, body: EpisodeIn, me: Client, s: Db):
        e = get_episode(s, episode_id)
        if body.instruction is not None:
            e.instruction = body.instruction
        if body.tags is not None:
            e.tags = list(dict.fromkeys(body.tags))
        s.commit()
        return episode_out(e)

    @app.put("/api/episodes/{episode_id}/review")
    def review(episode_id: int, body: ReviewIn, me: Client, s: Db):
        e = get_episode(s, episode_id)
        reason = (body.reason or "").strip()
        if body.grade != "GOOD" and not reason:
            raise HTTPException(422, "UNCERTAIN과 BAD에는 이유가 필요해요.")
        e.grade = body.grade
        e.reason = None if body.grade == "GOOD" else reason
        note(s, f"{e.dataset.name} #{e.index} 검수: {body.grade}")
        s.commit()
        return episode_out(e)

    app.include_router(ai_router(engine, robot, queue, act, eyes or Vision(), Db, Client))

    # ---- 상태 ------------------------------------------------------
    @app.get("/api/system")
    def system(s: Db):
        disk, mem = shutil.disk_usage(cfg.data_dir), psutil.virtual_memory()
        age = time.monotonic() - robot.last_step
        return {
            "cpu": psutil.cpu_percent(),
            "memory": {"used": mem.total - mem.available, "total": mem.total},
            "disk": {"used": disk.used, "total": disk.total},
            "loop_ok": age < 0.5 and robot.fault is None,
            "activities": [{"id": a.id, "message": a.message, "created_at": a.created_at.isoformat() + "Z"}
                           for a in s.scalars(select(Activity).order_by(Activity.id.desc()).limit(8))],
        }

    @app.get("/healthz")
    async def healthz():
        ok = time.monotonic() - robot.last_step < 2.0 and robot.fault is None
        return JSONResponse({"ok": ok}, status_code=200 if ok else 503)

    @app.websocket("/ws")
    async def ws(sock: WebSocket, client_id: str):
        await sock.accept()
        robot.connect(client_id)

        async def send():
            while True:
                await sock.send_json(robot.snapshot(client_id))
                await asyncio.sleep(1 / cfg.telemetry_hz)

        sender = asyncio.create_task(send())
        try:
            while True:  # 받을 내용은 없지만, 읽고 있어야 연결이 끊긴 것을 바로 안다
                await sock.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            robot.disconnect(client_id)

    # ---- 빌드된 화면 -------------------------------------------------
    if cfg.static_dir and cfg.static_dir.is_dir():
        root = cfg.static_dir.resolve()
        app.mount("/assets", StaticFiles(directory=root / "assets"))
        app.mount("/so101", StaticFiles(directory=root / "so101"))

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            return FileResponse(root / "index.html")

    return app
