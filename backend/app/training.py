"""학습 대기열. 한 번에 하나씩, 만든 순서대로 별도 프로세스에서 학습한다."""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from .db import Activity, Episode, TrainingJob, now

log = logging.getLogger(__name__)
BACKEND = Path(__file__).resolve().parent.parent


class TrainingQueue:
    def __init__(self, engine: Engine, data_dir: Path) -> None:
        self.engine = engine
        self.data_dir = data_dir.resolve()
        self._wake = asyncio.Event()
        # 대기열에서 꺼내기와 중단하기가 겹치면, 중단한 작업이 시작될 수 있다.
        self._lock = asyncio.Lock()
        self._current: tuple[int, asyncio.subprocess.Process] | None = None
        self._stopping = False

    def folder(self, job_id: int) -> Path:
        return self.data_dir / "training" / str(job_id)

    def checkpoints(self, job_id: int) -> list[int]:
        """작은 모델은 step_*.npz 파일, ACT는 step_* 폴더 하나가 체크포인트 하나다."""
        found = [p.stem for p in self.folder(job_id).glob("step_*.npz") if not p.name.endswith(".tmp.npz")]
        found += [p.parent.name for p in self.folder(job_id).glob("step_*/ready")]
        return sorted(int(name.removeprefix("step_")) for name in found)

    def checkpoint_path(self, job_id: int, step: int) -> Path:
        act = self.folder(job_id) / f"step_{step:06d}"
        return act if (act / "ready").exists() else act.with_suffix(".npz")

    def metrics(self, job_id: int) -> list[dict]:
        path = self.folder(job_id) / "metrics.jsonl"
        if not path.exists():
            return []
        # 쓰는 도중에 읽으면 마지막 줄이 잘려 있을 수 있다.
        return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]

    def notify(self) -> None:
        self._wake.set()

    async def stop(self, job_id: int) -> bool:
        """대기 중이거나 학습 중인 작업을 중단한다. 이미 끝난 작업이면 False."""
        async with self._lock:
            if self._current and self._current[0] == job_id:
                self._stopping = True
                if self._current[1].returncode is None:
                    self._current[1].terminate()
                return True
            return await asyncio.to_thread(self._cancel_queued, job_id)

    async def run(self) -> None:
        await asyncio.to_thread(self._fail_interrupted)
        try:
            while True:
                self._wake.clear()
                try:
                    ran = await self._run_next()
                except Exception:
                    log.exception("training queue failed")
                    ran = False
                    await asyncio.sleep(5)
                if not ran:
                    await self._wake.wait()
        finally:
            if self._current and self._current[1].returncode is None:
                self._current[1].kill()

    async def _run_next(self) -> bool:
        async with self._lock:
            job_id = await asyncio.to_thread(self._take)
            if job_id is None:
                return False
            env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "app.train", str(self.folder(job_id)), cwd=BACKEND, env=env)
            except OSError as e:
                await asyncio.to_thread(self._close, job_id, "failed", f"학습을 시작하지 못했어요: {e}")
                return True
            self._stopping = False
            self._current = (job_id, proc)
        code = await proc.wait()
        async with self._lock:
            self._current = None
            error = None
            if self._stopping:
                status = "stopped"
            elif code == 0:
                status = "completed"
            else:
                status, path = "failed", self.folder(job_id) / "error.txt"
                error = path.read_text() if path.exists() else f"학습 프로세스가 비정상 종료됐어요 (코드 {code})."
            await asyncio.to_thread(self._close, job_id, status, error)
        return True

    # ---- 아래는 스레드에서 실행되는 DB 작업 ------------------------------
    def _take(self) -> int | None:
        with Session(self.engine) as s:
            job = s.scalar(select(TrainingJob).where(TrainingJob.status == "queued", TrainingJob.kind == "small")
                           .order_by(TrainingJob.id).limit(1))
            if job is None:
                return None
            episodes = s.scalars(select(Episode).where(Episode.id.in_(job.episode_ids)).order_by(Episode.index)).all()
            folder = self.folder(job.id)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "config.json").write_text(json.dumps({
                "episodes": [str(self.data_dir / e.path) for e in episodes], "fps": job.dataset.fps,
                "steps": job.steps, "batch_size": job.batch_size, "learning_rate": job.learning_rate,
                "save_every": job.save_every, "seed": job.id,
            }))
            job.status, job.started_at = "training", now()
            s.commit()
            return job.id

    def _close(self, job_id: int, status: str, error: str | None) -> None:
        label = {"completed": "완료", "stopped": "중단", "failed": "실패"}[status]
        with Session(self.engine) as s:
            job = s.get(TrainingJob, job_id)
            job.status, job.error, job.finished_at = status, error, now()
            s.add(Activity(message=f"{job.name} 학습 {label}"))
            s.commit()

    def _cancel_queued(self, job_id: int) -> bool:
        with Session(self.engine) as s:
            job = s.get(TrainingJob, job_id)
            if not job or job.status != "queued":
                return False
            job.status, job.finished_at = "stopped", now()
            s.commit()
            return True

    def _fail_interrupted(self) -> None:
        with Session(self.engine) as s:
            for job in s.scalars(select(TrainingJob).where(TrainingJob.status == "training", TrainingJob.kind == "small")):
                job.status, job.finished_at = "failed", now()
                job.error = "학습 중에 서버가 다시 시작됐어요. 저장된 체크포인트는 쓸 수 있어요."
            s.commit()
