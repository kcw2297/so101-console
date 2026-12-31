"""ACT 학습을 RunPod GPU에서 돌린다. 콘솔이 하는 일은 맡기고, 지켜보고, 결과를 가져오는 것이다.

    에피소드 ─(LeRobot v3로 변환)→ Hugging Face ─→ RunPod(학습) ─→ Hugging Face ─→ 체크포인트

학습은 몇 시간이 걸리므로 콘솔이 다시 켜져도 이어서 지켜본다. 어떻게 끝나든 GPU 서버를 지우는
것이 먼저다. 콘솔이 꺼져 있을 때를 위해, 서버도 학습이 끝나거나 시간 제한이 되면 스스로 멈춘다.
"""

import asyncio
import base64
import importlib.util
import json
import logging
import os
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from .db import Activity, Episode, TrainingJob, now
from .runpod import RunPod, RunPodError

log = logging.getLogger(__name__)
BACKEND = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).with_name("pod_train.py")
LEROBOT = "0.7.1"
POLL_SEC = 20
GIVE_UP_SEC = 900  # 이만큼 계속 연결되지 않으면 실패로 본다
PHASES = {"export": "데이터 변환", "start": "GPU 서버 준비", "install": "GPU 서버 준비", "train": "학습", "fetch": "모델 내려받기"}


class Failed(Exception):
    pass


class Hub:
    """Hugging Face에서 쓰는 만큼만. 시험할 때 바꿔 끼운다."""

    def token(self) -> str | None:
        from huggingface_hub import get_token
        return get_token()

    def user(self) -> str:
        from huggingface_hub import whoami
        return whoami()["name"]

    def progress(self, repo: str) -> dict | None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
        try:
            return json.loads(Path(hf_hub_download(repo, "progress.json")).read_text())
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None  # 아직 GPU 서버가 준비 중이다

    def download(self, repo: str, folder: Path) -> None:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, local_dir=folder, allow_patterns="step_*/*")


class ActTrainer:
    def __init__(self, engine: Engine, data_dir: Path, runpod_key: str | None, hub: Hub | None = None,
                 runpod: RunPod | None = None) -> None:
        self.engine = engine
        self.data_dir = data_dir.resolve()
        self.hub = hub or Hub()
        self.runpod = runpod or (RunPod(runpod_key) if runpod_key else None)
        self._tasks: dict[int, asyncio.Task] = {}
        self._stops: dict[int, asyncio.Event] = {}

    def unavailable(self) -> str | None:
        """ACT 학습을 맡길 수 없는 이유. 없으면 None."""
        if self.runpod is None:
            return "RunPod API 키(CONSOLE_RUNPOD_API_KEY)가 없어요."
        if importlib.util.find_spec("lerobot") is None:
            return "이 서버에 LeRobot이 설치되어 있지 않아요."
        if not self.hub.token():
            return "Hugging Face에 로그인되어 있지 않아요."
        return None

    def folder(self, job_id: int) -> Path:
        return self.data_dir / "training" / str(job_id)

    def start(self) -> None:
        """대기 중이거나, 콘솔이 꺼지기 전에 돌고 있던 학습을 이어서 맡는다."""
        with Session(self.engine) as s:
            for job_id in s.scalars(select(TrainingJob.id).where(
                    TrainingJob.kind == "act", TrainingJob.status.in_(("queued", "training")))):
                self.launch(job_id)

    def launch(self, job_id: int) -> None:
        self._stops[job_id] = asyncio.Event()
        self._tasks[job_id] = asyncio.create_task(self._run(job_id))

    async def stop(self, job_id: int) -> bool:
        task = self._tasks.get(job_id)
        if task is None or task.done():
            return False
        self._stops[job_id].set()
        return True

    async def close(self) -> None:
        """콘솔이 꺼질 때. GPU 서버는 그대로 두고, 다시 켜지면 이어서 지켜본다."""
        for t in self._tasks.values():
            t.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        if self.runpod:
            await self.runpod.close()

    async def _run(self, job_id: int) -> None:
        status, error = "completed", None
        try:
            if reason := await asyncio.to_thread(self.unavailable):
                raise Failed(reason)
            await self._steps(job_id)
            if self._stops[job_id].is_set():
                status = "stopped"
        except (Failed, RunPodError) as e:
            status, error = "failed", str(e)
        except Exception as e:
            log.exception("ACT training %s failed", job_id)
            status, error = "failed", f"예상하지 못한 오류예요: {type(e).__name__}"
        if left := await self._clean_up(job_id):
            error = f"{error + ' ' if error else ''}{left}"
        await asyncio.to_thread(self._close, job_id, status, error)

    async def _steps(self, job_id: int) -> None:
        job = await asyncio.to_thread(self._load, job_id)
        stop = self._stops[job_id]
        if not job["remote"].get("pod_id"):
            await self._export(job_id, job, stop)
            if stop.is_set():
                return
            await self._start_pod(job_id, job)
        await self._watch(job_id, stop)
        await asyncio.to_thread(self._remember, job_id, phase="fetch")
        try:
            await self._clean_up(job_id)  # 내려받는 동안의 GPU 비용을 내지 않는다
            await asyncio.to_thread(self.hub.download, (await asyncio.to_thread(self._load, job_id))["remote"]["model_repo"],
                                    self.folder(job_id))
        except Exception as e:
            if not stop.is_set():
                raise Failed(f"학습한 모델을 내려받지 못했어요: {type(e).__name__}") from e
        for step in self.folder(job_id).glob("step_*"):
            if (step / "model.safetensors").exists() and (step / "config.json").exists():
                (step / "ready").touch()

    async def _export(self, job_id: int, job: dict, stop: asyncio.Event) -> None:
        user = await asyncio.to_thread(self.hub.user)
        base = f"{user}/so101-console-{job['key']}"
        folder = self.folder(job_id)
        await asyncio.to_thread(self._remember, job_id, phase="export", dataset_repo=f"{base}-data",
                                model_repo=f"{base}-act")
        await asyncio.to_thread(self._write_config, folder, {**job["config"], "dataset_repo": f"{base}-data"})
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "app.lerobot_io", "export", str(folder), cwd=BACKEND)
        wait, stopped = asyncio.create_task(proc.wait()), asyncio.create_task(stop.wait())
        try:
            await asyncio.wait({wait, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopped.cancel()
            if proc.returncode is None and not wait.done():
                proc.kill()
                await proc.wait()
        await asyncio.to_thread(shutil.rmtree, folder / "dataset", True)
        if not stop.is_set() and proc.returncode:
            path = folder / "error.txt"
            raise Failed(f"데이터를 변환하지 못했어요. {path.read_text() if path.exists() else ''}".strip())

    @staticmethod
    def _write_config(folder: Path, config: dict) -> None:
        shutil.rmtree(folder / "dataset", ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "error.txt").unlink(missing_ok=True)
        (folder / "config.json").write_text(json.dumps(config))

    async def _start_pod(self, job_id: int, job: dict) -> None:
        r = (await asyncio.to_thread(self._load, job_id))["remote"]
        # 서버를 만들자마자 콘솔이 꺼져도 두 대가 만들어지지 않게, 요청하기 전에 시간을 정해 저장해 둔다.
        stop_at = r.get("stop_at") or (datetime.now(UTC) + timedelta(hours=r["max_hours"])).isoformat(timespec="seconds")
        await asyncio.to_thread(self._remember, job_id, phase="start", stop_at=stop_at)
        c = job["config"]
        pod = await self.runpod.create(
            f"so101-console-{job['key']}", r["gpu"],
            ["bash", "-c", 'echo "$SCRIPT" | base64 -d > /tmp/pod_train.py && python3 /tmp/pod_train.py'],
            {"SCRIPT": base64.b64encode(SCRIPT.read_bytes()).decode(), "HF_TOKEN": self.hub.token(),
             "JOB": json.dumps({k: c[k] for k in ("steps", "batch_size", "learning_rate", "save_every", "seed")} | {
                 "augment": r.get("augment", False), "dataset_repo": r["dataset_repo"], "model_repo": r["model_repo"], "lerobot": LEROBOT,
                 "log_every": max(10, c["steps"] // 100)})},
            stop_at, f"so101-console-{job['key']}")
        await asyncio.to_thread(self._remember, job_id, pod_id=pod["id"], price=pod["cost"])

    async def _watch(self, job_id: int, stop: asyncio.Event) -> None:
        """학습이 끝나거나 중단될 때까지 기다린다."""
        lost = 0.0
        while not stop.is_set():
            r = (await asyncio.to_thread(self._load, job_id))["remote"]
            try:
                pod = await self.runpod.get(r["pod_id"])  # 먼저 물어야, 마지막으로 올린 결과를 놓치지 않는다
                progress = await asyncio.to_thread(self.hub.progress, r["model_repo"])
                lost = 0.0
            except Exception as e:  # 집 인터넷이 잠깐 끊겨도 학습은 계속되고 있다
                log.warning("ACT training %s: %s", job_id, e)
                lost += POLL_SEC
                if lost > GIVE_UP_SEC:
                    raise Failed("RunPod이나 Hugging Face와 오래 연결되지 않아 지켜보기를 그만뒀어요.") from e
            else:
                if progress:
                    await asyncio.to_thread(self._save_metrics, job_id, progress["rows"])
                    await asyncio.to_thread(self._remember, job_id, phase=progress["phase"])
                    if "code" in progress:
                        if progress["code"]:
                            raise Failed("GPU 서버에서 학습이 실패했어요.\n" + "\n".join(progress["tail"][-8:]))
                        return
                if pod is None or pod["status"] in ("EXITED", "ERROR", "TERMINATED"):
                    late = datetime.now(UTC) >= datetime.fromisoformat(r["stop_at"])
                    raise Failed("시간 제한이 되어 GPU 서버를 껐어요. step을 줄이거나 제한을 늘려 주세요." if late
                                 else "GPU 서버가 학습을 끝내지 못하고 멈췄어요.")
            try:
                await asyncio.wait_for(stop.wait(), POLL_SEC)
            except TimeoutError:
                pass

    async def _clean_up(self, job_id: int) -> str | None:
        """GPU 서버를 지운다. 끝내 지우지 못했으면 사용자에게 알릴 말을 돌려준다."""
        pod_id = (await asyncio.to_thread(self._load, job_id))["remote"].get("pod_id")
        if not pod_id:
            return None
        for wait in (0, 5, 20, 60):
            await asyncio.sleep(wait)
            try:
                await self.runpod.delete(pod_id)
                return None
            except RunPodError as e:
                log.warning("deleting pod %s: %s", pod_id, e)
        return "GPU 서버를 지우지 못했어요. RunPod 화면에서 Pod가 꺼졌는지 꼭 확인해 주세요."

    # ---- 아래는 스레드에서 실행되는 DB와 파일 작업 -------------------------
    def _load(self, job_id: int) -> dict:
        with Session(self.engine) as s:
            job = s.get(TrainingJob, job_id)
            if job.status == "queued":
                job.status, job.started_at = "training", now()
                s.commit()
            episodes = s.scalars(select(Episode).where(Episode.id.in_(job.episode_ids)).order_by(Episode.index)).all()
            return {
                "remote": job.remote, "key": f"{job.id}-{job.created_at:%Y%m%d%H%M%S}",
                "config": {"episodes": [{"path": str(self.data_dir / e.path), "task": e.instruction} for e in episodes],
                           "fps": job.dataset.fps, "steps": job.steps, "batch_size": job.batch_size,
                           "learning_rate": job.learning_rate, "save_every": job.save_every, "seed": job.id},
            }

    def _remember(self, job_id: int, **values) -> None:
        with Session(self.engine) as s:
            job = s.get(TrainingJob, job_id)
            job.remote = {**job.remote, **values}
            s.commit()

    def _save_metrics(self, job_id: int, rows: list[dict]) -> None:
        path = self.folder(job_id) / "metrics.jsonl"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.replace(tmp, path)

    def _close(self, job_id: int, status: str, error: str | None) -> None:
        label = {"completed": "완료", "stopped": "중단", "failed": "실패"}[status]
        with Session(self.engine) as s:
            job = s.get(TrainingJob, job_id)
            job.status, job.error, job.finished_at = status, error, now()
            s.add(Activity(message=f"{job.name} 학습 {label}"))
            s.commit()
