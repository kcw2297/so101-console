"""실제 SO-101 드라이버. 검은 리더암과 보라색 팔로워암을 LeRobot으로 읽고 쓴다.

직렬 통신은 한 번에 몇 ms씩 기다리므로 전용 스레드 하나가 50Hz로 맡고, 콘솔의 나머지는
마지막으로 읽은 값만 본다. 팔이 튀거나 떨어지지 않게 지키는 규칙은 다음과 같다.

- 힘은 사람이 켤 때만 들어온다. 켜기 직전에 모든 모터의 목표를 지금 자세로 맞춘다.
  (LeRobot의 기본 connect는 옛 목표가 남은 채로 힘을 켜서 팔이 튈 수 있어 쓰지 않는다.)
- 목표는 언제나 정해진 속도보다 빨리 움직이지 않고, 캘리브레이션한 범위를 벗어나지 않는다.
- 관절이 목표를 따라가지 못하면 무언가에 막힌 것으로 보고 그 자리에 멈춘다.
- 힘을 끌 때는 켰던 자세로 천천히 돌아간 뒤에 끈다. 그냥 끄면 팔이 떨어진다.
"""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

from .joints import BY_NAME, NAMES
from .robot import Refused, RobotDriver

log = logging.getLogger(__name__)

HZ = 50
RETRY = 3
DEG_PER_COUNT = 360 / 4096
MARGIN_DEG = 0.7  # 캘리브레이션한 범위의 양 끝에서 떨어져 있을 거리
MAX_OUTSIDE_DEG = 5.0  # 이보다 더 범위를 벗어나 있으면 힘을 켜지 않는다
MAX_LAG_DEG, MAX_LAG_SEC = 25.0, 0.6
MAX_JUMP_DEG = 8.0
MAX_START_DIFF_DEG = 30.0  # 두 팔의 자세가 이보다 다르면 텔레오퍼레이션을 시작하지 않는다
HEARTBEAT_SEC = 0.5  # 제어 루프가 이만큼 조용하면 콘솔이 멈춘 것으로 보고 팔을 세운다
LOST_SEC = 0.5
TEMP_READS = 3  # 온도는 가끔 엉뚱한 값이 섞여 온다. 연속으로 읽힌 값만 믿는다.
# 접어서 쉬는 자세에서 그리퍼 쪽 두 관절의 각도. 힘을 끌 때마다 손목이 목표에 1.2도쯤 못 미쳐 서고 힘이 빠지면 1도쯤
# 내려간다. 켠 순간의 자세로 돌아가면 그 차이가 쌓여 쉬는 각도가 한 번에 0.3도씩 밀리므로, 늘 같은 자세로 돌아간다.
FOLDED_REST = {"wrist_flex": 67.7, "wrist_roll": -6.0}
FOLDED_NEAR_DEG = 12.0  # 켰을 때 이보다 멀면 접힌 것이 아니다. 그때는 켠 순간의 자세로 돌아간다.
TOUCH_DEG, TOUCH_SEC = 5.0, 0.4  # 접으며 내려가는 손목이 이만큼 막히면 바닥에 닿은 것이라 거기서 힘을 뺀다
ARRIVED_DEG = 6.0  # 중력 때문에 목표보다 조금 처진 채 멈추므로 가상 로봇보다 넉넉하게 본다


@dataclass(frozen=True)
class HardwareConfig:
    follower_port: str = "/dev/so101_follower"
    leader_port: str = "/dev/so101_leader"
    follower_id: str = "follower"
    leader_id: str = "leader"
    slow: float = 15.0  # 자세 이동, 처음 맞추기, 돌아가기 (초당 도)
    fast: float = 90.0  # 텔레오퍼레이션과 모델 실행
    pan_limit: float = 45.0  # 힘을 켠 자리에서 좌우로 돌 수 있는 각도. 케이블이 감기지 않게 한다.
    gripper_gain: float = 2.5  # 리더의 방아쇠를 조금만 당겨도 그리퍼가 활짝 열리게


def lerobot_arms(cfg: HardwareConfig):
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

    follower = SOFollower(SOFollowerRobotConfig(port=cfg.follower_port, id=cfg.follower_id))
    leader = SOLeader(SOLeaderTeleopConfig(port=cfg.leader_port, id=cfg.leader_id))
    for arm in (follower, leader):
        if not arm.calibration:
            raise RuntimeError(f"캘리브레이션 파일이 없어요: {arm.calibration_fpath}")
    return follower, leader


class HardwareDriver(RobotDriver):
    kind = "real"
    needs_power = True
    move_timeout = 25.0

    def __init__(self, cfg: HardwareConfig, arms: Callable = lerobot_arms) -> None:
        self.cfg = cfg
        self._arms = arms
        self.follower = self.leader = None
        self._lock = threading.RLock()
        self._jobs: list[tuple[Callable[[], None], Future]] = []
        self._quit = threading.Event()
        self._thread: threading.Thread | None = None

        self.powered = False
        self.mode = "off"  # off | hold | align | signal | follow | return
        self.fault: str | None = "로봇팔에 연결하는 중이에요."
        self._sticky = False  # 사람이 확인해야 풀리는 오류
        self._connected = False
        self._pos = dict.fromkeys(NAMES, 0.0)
        self._leader_pos: dict[str, float] | None = None
        self._goal = dict(self._pos)
        self._target = dict(self._pos)
        self._speed = cfg.slow
        self._rest: dict[str, float] | None = None  # 힘을 켠 자세(접혀 있었으면 늘 같은 접힌 자세). 끌 때 여기로 돌아간다.
        self._touch_since: float | None = None
        self._signal: list[dict[str, float]] = []
        self._lag_since: dict[str, float] = {}
        self._last_ok = self._leader_ok = self._beat = time.monotonic()
        self._temps: dict[str, list[int]] = {n: [] for n in NAMES}
        self._volts: float | None = None
        self._weakest: str | None = None  # 전압이 가장 낮게 읽힌 관절
        self._steps = 0
        self._unit = dict.fromkeys(NAMES, 1.0)  # 1도에 해당하는 값. 그리퍼만 %라서 다르다.
        self._range = {n: (BY_NAME[n].lower, BY_NAME[n].upper) for n in NAMES}
        self._lo, self._hi = {}, {}

    # ---- 콘솔이 부르는 쪽 ---------------------------------------------
    def open(self) -> None:
        self._thread = threading.Thread(target=self._run, name="robot-arm", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """콘솔을 끌 때: 힘이 켜져 있으면 제자리로 돌아가 내려놓고 끈다."""
        if self._thread is None:
            return
        if self.powered and self._rest and not self.fault:
            self.power_off(now=False)
            end = time.monotonic() + self.move_timeout
            while self.powered and self.mode == "return" and time.monotonic() < end:
                time.sleep(0.05)
        if self.powered:
            log.warning("콘솔이 꺼지지만 팔이 떨어지지 않게 힘은 켜 둡니다.")
        self._quit.set()
        self._thread.join(3)

    def step(self, dt: float) -> None:
        self._beat = time.monotonic()  # 움직이는 일은 스레드가 한다. 여기서는 콘솔이 살아 있음만 알린다.

    def read_position(self) -> dict[str, float]:
        with self._lock:
            return dict(self._pos)

    def read_target(self) -> dict[str, float]:
        with self._lock:
            return dict(self._target if self.powered else self._pos)

    def read_command(self) -> dict[str, float]:
        with self._lock:
            return dict(self._goal)

    def read_leader(self, t: float) -> dict[str, float]:
        with self._lock:
            return self._from_leader() or dict(self._pos)

    def temperatures(self) -> dict[str, float]:
        with self._lock:
            return {n: float(min(v)) if len(v) == TEMP_READS else 0.0 for n, v in self._temps.items()}

    def info(self) -> dict:
        with self._lock:
            return {"mode": self.mode, "volts": self._volts, "weakest": self._weakest,
                    "leader": self._leader_pos is not None}

    def limits(self) -> dict[str, tuple[float, float]]:
        # 접어 둔 팔은 범위의 끝에 닿아 있다. 그 자세도 저장하고 다시 갈 수 있게 1도까지 봐준다.
        return {n: (lo, hi) if n == "gripper" else (round(lo - 1, 1), round(hi + 1, 1))
                for n, (lo, hi) in self._range.items()}

    def check_target(self, target: dict[str, float]) -> None:
        for n, v in target.items():
            lo, hi = self._limit(n)
            slack = 2.0 * self._unit[n]  # 이만큼은 거절하지 않고 끝에서 멈춘다
            if not lo - slack <= v <= hi + slack:
                raise ValueError(f"{BY_NAME[n].label}은 지금 {lo:.0f}~{hi:.0f} 사이로만 움직일 수 있어요.")

    def set_target(self, target: dict[str, float], fast: bool = False) -> None:
        with self._lock:
            if not self.powered or self.fault or self.mode == "return":
                return
            self.mode = "hold"
            self._target.update({n: self._clip(n, v) for n, v in target.items()})
            self._speed = self.cfg.fast if fast else self.cfg.slow

    def hold(self) -> None:
        with self._lock:
            if self.powered:
                self._freeze()

    def arrived(self, target: dict[str, float]) -> bool:
        with self._lock:
            for n, v in target.items():
                v = self._clip(n, v)
                if abs(self._goal[n] - v) > 0.1:
                    return False
                # 물건을 쥐고 있으면 그리퍼는 목표까지 닫히지 않는다.
                if n != "gripper" and abs(self._pos[n] - v) > ARRIVED_DEG:
                    return False
            return True

    def start_teleop(self) -> None:
        with self._lock:
            leader = self._from_leader()
            if leader is None:
                raise Refused("리더암을 읽지 못하고 있어요. 전원과 USB를 확인해 주세요.")
            far = [BY_NAME[n].label for n in NAMES
                   if n != "gripper" and abs(leader[n] - self._pos[n]) > MAX_START_DIFF_DEG]
            if far:
                raise Refused(f"두 팔의 자세가 많이 달라요 ({', '.join(far)}). 리더암을 팔로워와 비슷하게 놓아 주세요.")
            self.mode = "align"
            self._lag_since.clear()

    @property
    def following(self) -> bool:
        return self.mode == "follow"

    def follow(self, t: float) -> None:
        """리더암은 스레드가 직접 따라간다. 콘솔을 한 번 거치면 그만큼 늦어진다."""

    def power_on(self) -> None:
        self._do(self._power_on)

    def power_off(self, now: bool) -> None:
        if not now and (self._rest is None or self.fault):
            raise Refused("돌아갈 자세를 알 수 없거나 오류가 있어요. 팔을 손으로 받친 뒤 '바로 끄기'를 눌러 주세요.")
        self._do(self._torque_off if now else self._return)

    def recover(self) -> None:
        if not self._connected:
            raise Refused("아직 로봇팔과 연결되지 않았어요. 전원과 USB를 확인해 주세요.")
        with self._lock:
            self.fault, self._sticky = None, False
            if self.powered:
                self._freeze()

    # ---- 스레드 안에서만 도는 쪽 ----------------------------------------
    def _do(self, job: Callable[[], None]) -> None:
        """직렬 포트는 스레드 하나만 쓴다. 그래서 힘 켜고 끄기도 스레드에 부탁하고 기다린다."""
        done: Future = Future()
        with self._lock:
            self._jobs.append((job, done))
        try:
            done.result(timeout=15)
        except TimeoutError:
            done.cancel()  # 아직 시작하지 않았다면 나중에 갑자기 실행되지 않게 한다
            raise Refused("로봇팔이 응답하지 않아요.") from None
        except ConnectionError as e:
            log.exception("motor command failed")
            raise Refused("모터와 통신하지 못했어요. 전원과 USB를 확인해 주세요.") from e

    def _run(self) -> None:
        while not self._quit.is_set():
            start = time.monotonic()
            try:
                if self.follower is None:
                    self._connect()
                self._cycle(start)
                self._run_jobs()
            except Exception as e:
                self._failed(e, start)
            self._quit.wait(max(0.001, 1 / HZ - (time.monotonic() - start)))
        self._drop_jobs("콘솔이 꺼지는 중이에요.")
        self._disconnect()

    def _run_jobs(self) -> None:
        while self._jobs:
            with self._lock:
                job, done = self._jobs.pop(0)
            if not done.set_running_or_notify_cancel():
                continue
            try:
                job()
            except Exception as e:
                done.set_exception(e)
            else:
                done.set_result(None)
            self._last_ok = time.monotonic()

    def _drop_jobs(self, why: str) -> None:
        with self._lock:
            jobs, self._jobs = self._jobs, []
        for _, done in jobs:
            if done.set_running_or_notify_cancel():
                done.set_exception(Refused(why))

    def _failed(self, e: Exception, now: float) -> None:
        if self._connected and now - self._last_ok < LOST_SEC:
            return  # 가끔 한 번씩 깨지는 응답은 다음 주기에 다시 읽는다
        if self._connected or self.fault != str(e):
            log.warning("arm: %s", e)
        with self._lock:
            self._connected = False
            if not self._sticky:
                self.fault = "로봇팔과 통신이 끊겼어요. 모터 전원과 USB를 확인해 주세요."
                self._sticky = self.powered  # 힘이 켜진 채 끊겼다면 다시 이어져도 사람이 확인해야 한다
            if self.powered:
                self.mode = "hold"
        self._drop_jobs("로봇팔과 통신이 끊겼어요.")
        self._disconnect()
        self._quit.wait(1.5)

    def _connect(self) -> None:
        follower, leader = self._arms(self.cfg)
        try:
            follower.bus.connect()
            if not follower.bus.is_calibrated:
                raise RuntimeError("모터에 저장된 값이 캘리브레이션 파일과 달라요.")
            torque = follower.bus.sync_read("Torque_Enable", normalize=False, num_retry=RETRY)
            present = follower.bus.sync_read("Present_Position", num_retry=RETRY)
        except Exception:
            _close_bus(follower)
            raise
        self.follower, self.leader = follower, leader
        cal = follower.bus.calibration
        for n in NAMES:
            span = (cal[n].range_max - cal[n].range_min) * DEG_PER_COUNT
            if n == "gripper":
                self._unit[n] = 100 / span
                self._range[n] = (0.0, 100.0)
            else:
                self._range[n] = (-span / 2, span / 2)
        with self._lock:
            self._pos = {n: float(present[n]) for n in NAMES}
            self._freeze()
            # 콘솔이 갑자기 죽었다 살아났다면 모터는 아직 버티고 있을 수 있다.
            was, self.powered = self.powered, any(torque.values())
            if self.powered and not was:
                self._rest = None
                self._set_pan(self._pos["shoulder_pan"])
            self.mode = "hold" if self.powered else "off"
            self._connected, self._last_ok = True, time.monotonic()
            if not self._sticky:
                self.fault = None
        self._connect_leader()

    def _connect_leader(self) -> None:
        try:
            self.leader.bus.connect()
            if not self.leader.bus.is_calibrated:
                raise RuntimeError("리더암의 값이 캘리브레이션 파일과 달라요.")
        except Exception as e:  # 리더암 없이도 자세 이동과 모델 실행은 할 수 있다
            log.warning("leader: %s", e)
            _close_bus(self.leader)

    def _disconnect(self) -> None:
        for arm in (self.follower, self.leader):
            if arm is not None:
                _close_bus(arm)
        self.follower = self.leader = None
        self._leader_pos = None

    def _cycle(self, now: float) -> None:
        bus = self.follower.bus
        present = {n: float(v) for n, v in bus.sync_read("Present_Position", num_retry=RETRY).items()}
        self._read_leader(now)
        with self._lock:
            self._pos = present
            if self.powered:
                self._plan(now)
                self._advance()
            else:
                self._goal, self._target = dict(present), dict(present)
            goal, powered = dict(self._goal), self.powered
        if powered:
            bus.sync_write("Goal_Position", goal)
            self._check_lag(present, goal, now)
            if self.mode == "return":
                if self._touched(present, goal, now):
                    self._torque_off()
                elif all(abs(goal[n] - self._rest[n]) < 0.05 for n in NAMES):
                    time.sleep(0.3)
                    self._torque_off()
        if self._steps % 10 == 0:
            self._read_slow(bus)
        self._steps += 1
        self._last_ok = time.monotonic()

    def _read_leader(self, now: float) -> None:
        if not self.leader.bus.is_connected:
            if self._steps % (HZ * 3) == 0 and not self.powered:
                self._connect_leader()
            return
        try:
            values = self.leader.bus.sync_read("Present_Position", num_retry=RETRY)
            with self._lock:
                self._leader_pos, self._leader_ok = {n: float(v) for n, v in values.items()}, now
        except Exception as e:
            if now - self._leader_ok > LOST_SEC:
                log.warning("leader: %s", e)
                with self._lock:
                    self._leader_pos = None
                    if self.mode in ("align", "signal", "follow"):
                        self._stop_with("리더암과 통신이 끊겨 멈췄어요.")
                _close_bus(self.leader)

    def _read_slow(self, bus) -> None:
        temps = bus.sync_read("Present_Temperature", normalize=False, num_retry=RETRY)
        volts = bus.sync_read("Present_Voltage", normalize=False, num_retry=RETRY)
        with self._lock:
            for n in NAMES:
                self._temps[n] = [*self._temps[n], temps[n]][-TEMP_READS:]
            self._weakest = min(volts, key=volts.get)
            self._volts = volts[self._weakest] / 10

    def _plan(self, now: float) -> None:
        """이번 주기에 어디로, 얼마나 빨리 갈지 정한다."""
        if self.mode in ("align", "signal", "follow"):
            if now - self._beat > HEARTBEAT_SEC:
                self._stop_with("콘솔이 잠시 멈춰서 팔을 세웠어요.")
                return
            leader = self._from_leader()
            if self.mode == "align":
                self._target, self._speed = leader, self.cfg.slow
                if all(abs(self._goal[n] - leader[n]) <= self._unit[n] for n in NAMES):
                    self.mode = "signal"
                    pose = dict(self._goal)
                    swing = -20.0 if pose["gripper"] > 75 else 20.0
                    self._signal = [{**pose, "gripper": self._clip("gripper", pose["gripper"] + swing)}, pose]
            elif self.mode == "signal":  # 그리퍼를 한 번 벌렸다 닫아, 이제부터 따라간다고 알린다
                self._target = dict(self._signal[0])
                if abs(self._goal["gripper"] - self._target["gripper"]) < 0.1:
                    self._signal.pop(0)
                    if not self._signal:
                        self.mode = "follow"
            else:
                self._target, self._speed = leader, self.cfg.fast
        elif self.mode == "return":
            self._target, self._speed = dict(self._rest), self.cfg.slow

    def _advance(self) -> None:
        for n in NAMES:
            limit = self._speed * self._unit[n] / HZ
            self._goal[n] += max(-limit, min(limit, self._target[n] - self._goal[n]))

    def _touched(self, present: dict, goal: dict, now: float) -> bool:
        """어깨와 팔꿈치는 다 접혔는데 손목만 막혀 있는지."""
        folded = all(abs(present[n] - self._rest[n]) < TOUCH_DEG for n in ("shoulder_lift", "elbow_flex"))
        if self._rest["elbow_flex"] < 85 or not folded or abs(present["wrist_flex"] - goal["wrist_flex"]) < TOUCH_DEG:
            self._touch_since = None
            return False
        self._touch_since = self._touch_since or now
        return now - self._touch_since > TOUCH_SEC

    def _check_lag(self, present: dict, goal: dict, now: float) -> None:
        for n in NAMES:
            if n == "gripper" or abs(present[n] - goal[n]) <= MAX_LAG_DEG:
                self._lag_since.pop(n, None)
            elif now - self._lag_since.setdefault(n, now) > MAX_LAG_SEC:
                with self._lock:
                    self._stop_with(f"{BY_NAME[n].label}이 목표를 따라가지 못해 멈췄어요. 걸린 것이 없는지 확인해 주세요.")
                return

    def _power_on(self) -> None:
        if self.powered:
            return
        if self.fault:
            raise Refused(self.fault)
        bus = self.follower.bus
        # LeRobot의 configure는 끝나면서 힘을 켠다. 목표를 맞추기 전이라 그 부분만 막고 부른다.
        bus.enable_torque = lambda *a, **k: None
        try:
            self.follower.configure()
        finally:
            del bus.enable_torque
        bus.disable_torque(num_retry=RETRY)
        if any(bus.sync_read("Torque_Enable", normalize=False, num_retry=RETRY).values()):
            raise Refused("모터의 힘이 이미 켜져 있어 안전하게 시작할 수 없어요.")
        if self.leader.bus.is_connected:
            self.leader.bus.disable_torque(num_retry=RETRY)

        pos = {n: float(v) for n, v in bus.sync_read("Present_Position", num_retry=RETRY).items()}
        for n in NAMES:
            lo, hi = self._range[n]
            if n != "gripper" and not lo - MAX_OUTSIDE_DEG <= pos[n] <= hi + MAX_OUTSIDE_DEG:
                raise Refused(f"{BY_NAME[n].label}이 캘리브레이션한 범위를 벗어나 있어요.")
        raw = bus.sync_read("Present_Position", normalize=False, num_retry=RETRY)
        for n in NAMES:
            bus.write("Goal_Position", n, raw[n], normalize=False, num_retry=RETRY)
        goal = bus.sync_read("Goal_Position", normalize=False, num_retry=RETRY)
        now = bus.sync_read("Present_Position", normalize=False, num_retry=RETRY)
        if any(abs(goal[n] - now[n]) > 25 for n in NAMES):
            raise Refused("목표를 지금 자세로 맞추지 못했어요. 팔을 가만히 둔 채 다시 시도해 주세요.")

        try:
            bus.enable_torque(num_retry=RETRY)
        except Exception:
            bus.disable_torque(num_retry=5)  # 몇 개만 켜진 채로 두지 않는다
            raise
        with self._lock:
            self._pos, self._rest, self._touch_since = pos, self._resting(pos), None
            self._set_pan(pos["shoulder_pan"])
            self._freeze()
            self.powered = True
        time.sleep(0.3)
        after = bus.sync_read("Present_Position", num_retry=RETRY)
        with self._lock:
            self._pos = {n: float(after[n]) for n in NAMES}
            if any(abs(after[n] - pos[n]) > MAX_JUMP_DEG * self._unit[n] for n in NAMES):
                self._stop_with("힘을 켤 때 팔이 움직여서 멈췄어요.")

    @staticmethod
    def _resting(pos: dict[str, float]) -> dict[str, float]:
        """힘을 끌 때 돌아갈 자세."""
        folded = pos["shoulder_lift"] < -85 and pos["elbow_flex"] > 85 and all(
            abs(pos[n] - v) < FOLDED_NEAR_DEG for n, v in FOLDED_REST.items())
        return {**pos, **FOLDED_REST} if folded else dict(pos)

    def _torque_off(self) -> None:
        self.follower.bus.disable_torque(num_retry=5)
        with self._lock:
            self.powered, self.mode, self._rest = False, "off", None
            self._goal, self._target = dict(self._pos), dict(self._pos)

    def _return(self) -> None:
        with self._lock:
            if self.powered:
                self._freeze()
                self.mode = "return"

    def _stop_with(self, why: str) -> None:
        log.warning("stopped: %s", why)
        self.fault, self._sticky = why, True
        self._freeze()

    def _freeze(self) -> None:
        self._goal, self._target = dict(self._pos), dict(self._pos)
        self._lag_since.clear()
        self.mode = "hold"

    def _set_pan(self, center: float) -> None:
        self._lo["shoulder_pan"], self._hi["shoulder_pan"] = center - self.cfg.pan_limit, center + self.cfg.pan_limit

    def _limit(self, n: str) -> tuple[float, float]:
        lo, hi = self._range[n]
        margin = MARGIN_DEG * self._unit[n]
        return max(lo + margin, self._lo.get(n, lo)), min(hi - margin, self._hi.get(n, hi))

    def _clip(self, n: str, v: float) -> float:
        lo, hi = self._limit(n)
        return max(lo, min(hi, v))

    def _from_leader(self) -> dict[str, float] | None:
        if self._leader_pos is None:
            return None
        out = dict(self._leader_pos)
        out["gripper"] = min(100.0, out["gripper"] * self.cfg.gripper_gain)
        return {n: self._clip(n, out[n]) for n in NAMES}


def _close_bus(arm) -> None:
    try:
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=False)  # 여기서 힘을 끄면 팔이 떨어진다
    except Exception:
        log.exception("closing serial port failed")
