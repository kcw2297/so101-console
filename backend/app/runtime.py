"""로봇 하나를 맡는 런타임: 제어 루프, 제어 권한(점유), 텔레오퍼레이션, 기록, 실행 중인 작업.

모든 상태는 이벤트 루프 한 곳에서만 바뀐다. 그래서 잠금 없이도
"권한 확인"과 "명령 실행" 사이에 다른 요청이 끼어들지 못한다.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .cameras import Cameras
from .joints import NAMES, validate_pose
from .robot import RobotDriver
from .tasks import Task, TaskFailed

log = logging.getLogger(__name__)
CONTROL_HZ = 60
MAX_RECORD_SEC = 120  # 화면은 저장할 때까지 메모리에 두므로 길이를 제한한다 (1분에 약 200MB)


class Conflict(Exception):
    """지금 상태에서는 할 수 없는 요청 (HTTP 409)."""


@dataclass
class Owner:
    client_id: str
    name: str
    last_seen: float


@dataclass
class Recording:
    dataset: str
    instruction: str
    tags: list[str]
    phase: str = "recording"  # recording | review | saving. 스스로 하는 기록은 waiting에서 시작한다.
    state: list[list[float]] = field(default_factory=list)
    action: list[list[float]] = field(default_factory=list)
    images: dict[str, list[bytes]] = field(default_factory=dict)
    problem: str | None = None  # 기록이 저절로 끝난 이유
    auto: bool = False  # 작업이 스스로 시작하고 끝내는 기록. 사람이 저장을 누르지 않는다.
    grade: str | None = None
    reason: str | None = None


@dataclass
class Finished:
    task: Task
    status: str  # completed | stopped | failed
    message: str | None
    recording: Recording | None = None


class RobotRuntime:
    def __init__(self, driver: RobotDriver, fps: int, lease_sec: float,
                 clock: Callable[[], float] = time.monotonic, cameras: Cameras | None = None) -> None:
        self.driver = driver
        self.fps = fps
        self.cameras = cameras or Cameras({})
        self.lease_sec = lease_sec
        self.clock = clock
        self.owner: Owner | None = None
        self.connections: dict[str, int] = {}
        self.teleop_elapsed: float | None = None
        self.recording: Recording | None = None
        self.task: Task | None = None  # 추론이나 에이전트. 한 번에 하나만 로봇을 움직인다.
        self.on_finished: Callable[[Finished], None] = lambda _: None
        self._frame_acc = 0.0
        self.last_step = clock()
        self._loop_fault: str | None = None

    @property
    def fault(self) -> str | None:
        return self._loop_fault or self.driver.fault

    # ---- 제어 권한 -------------------------------------------------
    def connect(self, client_id: str) -> None:
        self.connections[client_id] = self.connections.get(client_id, 0) + 1

    def disconnect(self, client_id: str) -> None:
        left = self.connections.get(client_id, 0) - 1
        if left > 0:
            self.connections[client_id] = left
        else:
            self.connections.pop(client_id, None)
            if self.owner and self.owner.client_id == client_id:
                self.owner.last_seen = self.clock()

    def claim(self, client_id: str, name: str) -> None:
        if self.owner and self.owner.client_id != client_id:
            raise Conflict(f"{self.owner.name} 님이 로봇을 사용 중이에요.")
        self.owner = Owner(client_id, name, self.clock())

    def release(self, client_id: str) -> None:
        self.require_owner(client_id)
        if self.recording:
            raise Conflict("기록을 저장하거나 버린 뒤에 놓을 수 있어요.")
        if self.teleop_elapsed is not None:
            raise Conflict("텔레오퍼레이션을 끈 뒤에 놓을 수 있어요.")
        self._require_no_task()
        if self.driver.needs_power and self.driver.powered:
            raise Conflict("로봇팔의 힘을 끈 뒤에 놓을 수 있어요.")
        self.owner = None

    def require_owner(self, client_id: str) -> None:
        if self.owner is None:
            raise Conflict("먼저 로봇 제어 권한을 가져와 주세요.")
        if self.owner.client_id != client_id:
            raise Conflict(f"{self.owner.name} 님이 로봇을 사용 중이에요.")
        self.owner.last_seen = self.clock()

    def _expire_owner(self) -> None:
        o = self.owner
        if o is None or o.client_id in self.connections:
            return
        if self.clock() - o.last_seen > self.lease_sec:
            # 조작하던 사람이 사라졌으므로 로봇부터 세운다. 기록한 프레임은 검토 단계로 남긴다.
            log.warning("control lease expired: %s", o.name)
            if self.driver.info().get("mode") != "return":  # 내려놓고 힘을 끄는 중이면 끝까지 가게 둔다
                self._halt()
            self.owner = None

    # ---- 움직임 ----------------------------------------------------
    def _halt(self) -> None:
        self.teleop_elapsed = None
        self.driver.hold()
        if self.recording and self.recording.phase == "recording" and not self.recording.auto:
            self.recording.phase = "review"
        if self.task:
            self._finish("stopped", None)

    def stop(self) -> None:
        """정지는 권한과 상관없이 누구나 할 수 있다."""
        self._halt()

    def run_pose(self, client_id: str, pose: dict[str, float]) -> None:
        self.require_owner(client_id)
        if self.teleop_elapsed is not None:
            raise Conflict("텔레오퍼레이션을 끈 뒤에 포즈를 실행할 수 있어요.")
        self._require_no_task()
        self._require_healthy()
        validate_pose(pose, self.driver.limits())
        self.driver.check_target(pose)
        self.driver.set_target(pose)

    def set_teleop(self, client_id: str, on: bool) -> None:
        self.require_owner(client_id)
        if on:
            self._require_no_task()
            self._require_healthy()
            if self.teleop_elapsed is None:
                self.driver.start_teleop()
                self.teleop_elapsed = 0.0
        else:
            if self.recording and self.recording.phase == "recording":
                raise Conflict("기록을 끝낸 뒤에 텔레오퍼레이션을 끌 수 있어요.")
            self.teleop_elapsed = None
            self.driver.hold()

    def _require_healthy(self) -> None:
        if self.fault:
            raise Conflict(f"로봇 오류를 먼저 확인해 주세요: {self.fault}")
        if not self.driver.powered:
            raise Conflict("로봇팔의 힘이 꺼져 있어요. 먼저 힘을 켜 주세요.")

    # ---- 모터의 힘 -------------------------------------------------
    async def set_power(self, client_id: str, on: bool, now: bool = False) -> None:
        """켜기와 천천히 끄기는 제어 중인 사람만. 바로 끄기는 팔이 떨어지므로 역시 제어 중인 사람만 한다."""
        self.require_owner(client_id)
        if on:
            if self.fault:
                raise Conflict(f"로봇 오류를 먼저 확인해 주세요: {self.fault}")
            self._require_no_task()
            await asyncio.to_thread(self.driver.power_on)
        else:
            self._halt()
            await asyncio.to_thread(self.driver.power_off, now)

    def recover(self, client_id: str) -> None:
        self.require_owner(client_id)
        self.driver.recover()
        self._loop_fault = None

    async def shutdown(self) -> None:
        self._halt()
        await asyncio.to_thread(self.driver.close)
        await asyncio.to_thread(self.cameras.close)

    # ---- 작업: 추론과 에이전트 ----------------------------------------
    def start_task(self, client_id: str, task: Task, recording: Recording | None = None) -> None:
        self.require_ready(client_id)
        if recording:
            if self.cameras.all() is None:
                raise Conflict("카메라 화면이 들어오지 않고 있어요. 연결을 확인해 주세요.")
            self._frame_acc = 0.0
            self.recording = recording
        self.task = task

    def require_ready(self, client_id: str) -> None:
        """작업을 시작할 수 있는가. 모델을 여는 데 시간이 걸리므로 열기 전에도 확인한다."""
        self.require_owner(client_id)
        self._require_healthy()
        self._require_no_task()
        if self.recording:
            raise Conflict("기록을 저장하거나 버린 뒤에 실행할 수 있어요.")
        if self.teleop_elapsed is not None:
            raise Conflict("텔레오퍼레이션을 끈 뒤에 실행할 수 있어요.")

    def pause_task(self, client_id: str, on: bool) -> None:
        self.require_owner(client_id)
        if not self.task or not self.task.can_pause:
            raise Conflict("멈춰 둘 수 있는 작업이 없어요.")
        self.task.paused = on

    def _require_no_task(self) -> None:
        if self.task:
            raise Conflict(f"'{self.task.title}' 실행이 끝난 뒤에 할 수 있어요.")

    def _finish(self, status: str, message: str | None) -> None:
        task, self.task = self.task, None
        self.driver.hold()
        task.close()
        rec = self.recording if self.recording and self.recording.auto else None
        if rec:
            self.recording = None
        self.on_finished(Finished(task, status, message, rec))

    def _tick_task(self, dt: float) -> None:
        try:
            done = self.task.tick(self.driver, dt)
        except TaskFailed as e:
            self._finish("failed", str(e))
        except Exception:  # 작업의 오류로 제어 루프까지 멈추지 않게 작업만 실패로 끝낸다
            log.exception("task failed")
            self._finish("failed", "예상하지 못한 오류로 멈췄어요. 서버 기록을 확인해 주세요.")
        else:
            if done:
                self._finish("completed", None)

    # ---- 기록 ------------------------------------------------------
    def start_recording(self, client_id: str, dataset: str, instruction: str, tags: list[str]) -> None:
        self.require_owner(client_id)
        self._require_healthy()
        if self.recording:
            raise Conflict("진행 중인 기록이 있어요. 저장하거나 버린 뒤에 시작해 주세요.")
        if self.teleop_elapsed is None:
            raise Conflict("텔레오퍼레이션을 켠 뒤에 기록할 수 있어요.")
        if not self.driver.following:
            raise Conflict("팔로워암이 리더암에 자세를 맞추는 중이에요. 그리퍼가 한 번 움직이면 시작해 주세요.")
        if self.cameras.all() is None:
            raise Conflict("카메라 화면이 들어오지 않고 있어요. 연결을 확인해 주세요.")
        self._frame_acc = 0.0
        self.recording = Recording(dataset, instruction, tags, images={n: [] for n in self.cameras.names})

    def finish_recording(self, client_id: str) -> None:
        self.require_owner(client_id)
        if not self.recording or self.recording.phase != "recording":
            raise Conflict("기록 중이 아니에요.")
        self.recording.phase = "review"

    def reviewed_recording(self, client_id: str) -> Recording:
        self.require_owner(client_id)
        if not self.recording or self.recording.phase != "review":
            raise Conflict("저장할 기록이 없어요.")
        return self.recording

    def discard_recording(self, client_id: str) -> None:
        self.reviewed_recording(client_id)
        self.recording = None

    # ---- 루프 ------------------------------------------------------
    def tick(self, dt: float) -> None:
        self._expire_owner()
        if self.driver.fault and (self.teleop_elapsed is not None or self.task):
            if self.task:
                self._finish("failed", self.driver.fault)
            self._halt()
        if self.teleop_elapsed is not None:
            self.teleop_elapsed += dt
            self.driver.follow(self.teleop_elapsed)
        elif self.task:
            self._tick_task(dt)
        self.driver.step(dt)
        rec = self.recording
        if rec and rec.phase == "recording":
            self._frame_acc += dt * self.fps
            if self._frame_acc >= 1.0:
                self._frame_acc -= 1.0
                self._record_frame(rec)
        self.last_step = self.clock()

    def _record_frame(self, rec: Recording) -> None:
        shots = self.cameras.all()
        if shots is None:
            rec.phase, rec.problem = "review", "카메라 화면이 끊겨 기록을 끝냈어요."
            return
        for name, jpeg in shots.items():
            rec.images[name].append(jpeg)
        pos, target = self.driver.read_position(), self.driver.read_command()
        rec.state.append([round(pos[n], 3) for n in NAMES])
        rec.action.append([round(target[n], 3) for n in NAMES])
        if shots and len(rec.state) >= MAX_RECORD_SEC * self.fps:
            rec.phase, rec.problem = "review", f"한 번에 {MAX_RECORD_SEC}초까지 기록할 수 있어 여기서 끝냈어요."

    async def run(self) -> None:
        period = 1.0 / CONTROL_HZ
        last = self.clock()
        while True:
            await asyncio.sleep(max(0.0, period - (self.clock() - last)))
            t = self.clock()
            # 서버가 잠깐 멈췄다 돌아와도 한 번에 크게 움직이지 않게 dt를 제한한다.
            dt, last = min(t - last, 0.05), t
            try:
                self.tick(dt)
            except Exception as e:  # 루프가 죽으면 로봇을 세울 사람도 없으므로 오류로 남긴다
                if self._loop_fault is None:
                    log.exception("control loop failed")
                self._loop_fault = str(e) or type(e).__name__
                self.teleop_elapsed = None
                if self.recording and self.recording.auto:
                    self.recording = None
                if self.task:
                    self.task.close()
                self.task = None
                self.driver.hold()

    def snapshot(self, viewer: str) -> dict:
        rec = self.recording
        return {
            "position": {k: round(v, 2) for k, v in self.driver.read_position().items()},
            "target": {k: round(v, 2) for k, v in self.driver.read_target().items()},
            "temperature": self.driver.temperatures(),
            "teleop": self.teleop_elapsed is not None,
            # client_id는 권한 증명으로 쓰이므로 다른 사람에게 보내지 않는다.
            "owner": {"name": self.owner.name, "mine": self.owner.client_id == viewer} if self.owner else None,
            "recording": {
                "dataset": rec.dataset, "phase": rec.phase, "frames": len(rec.state),
                "seconds": round(len(rec.state) / self.fps, 1), "problem": rec.problem,
            } if rec and not rec.auto else None,
            "task": self.task.snapshot() if self.task else None,
            "following": self.teleop_elapsed is not None and self.driver.following,
            "powered": self.driver.powered,
            "arm": self.driver.info(),
            "fault": self.fault,
        }
