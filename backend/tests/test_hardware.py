"""실제 로봇 드라이버의 안전 규칙. 진짜 모터 대신 레지스터를 흉내 낸 가짜 버스를 쓴다."""

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.hardware import FOLDED_REST, HardwareConfig, HardwareDriver
from app.joints import NAMES, validate_pose
from app.main import create_app
from app.robot import Refused

CODE = "correct-horse-battery"
A = {"X-Client-Id": "client-aaaa", "X-Access-Code": CODE}
CAL = {n: SimpleNamespace(range_min=1000, range_max=3000) for n in NAMES}


def units(n, raw):
    return (raw - 1000) / 20 if n == "gripper" else (raw - 2000) * 360 / 4095


def counts(n, v):
    return int(v * 20 + 1000) if n == "gripper" else int(v * 4095 / 360 + 2000)


class FakeBus:
    """힘이 켜져 있으면 모터는 목표로 빠르게 간다. 옛 목표가 남아 있으면 실제처럼 튄다."""

    def __init__(self):
        self.calibration, self.is_calibrated, self.is_connected = CAL, True, False
        self.pos = {n: 2000 for n in NAMES}
        self.goal = dict.fromkeys(NAMES, 0)  # 전원을 막 켠 모터의 목표는 0이다
        self.torque = dict.fromkeys(NAMES, 0)
        self.stuck, self.dead, self.moves = set(), False, []

    def connect(self):
        self._alive()
        self.is_connected = True

    def disconnect(self, disable_torque=True):
        assert not disable_torque, "포트를 닫으면서 힘을 끄면 팔이 떨어진다"
        self.is_connected = False

    def _alive(self):
        if self.dead:
            raise ConnectionError("no answer")

    def sync_read(self, name, normalize=True, num_retry=0):
        self._alive()
        if name == "Present_Position":
            self._move()
            return {n: units(n, r) for n, r in self.pos.items()} if normalize else dict(self.pos)
        return {"Goal_Position": dict(self.goal), "Torque_Enable": dict(self.torque),
                "Present_Temperature": dict.fromkeys(NAMES, 31),
                "Present_Voltage": dict.fromkeys(NAMES, 121)}[name]

    def _move(self):
        for n in NAMES:
            if self.torque[n] and n not in self.stuck:
                self.pos[n] = self.goal[n]

    def write(self, name, motor, value, normalize=True, num_retry=0):
        self._alive()
        assert name == "Goal_Position" and not normalize
        self.goal[motor] = value

    def sync_write(self, name, values):
        self._alive()
        new = {n: counts(n, v) for n, v in values.items()}
        self.moves.append(max(abs(new[n] - self.goal[n]) for n in NAMES if n != "gripper"))
        self.goal.update(new)
        self._move()

    def enable_torque(self, num_retry=0):
        self._alive()
        self.torque = dict.fromkeys(NAMES, 1)

    def disable_torque(self, num_retry=0):
        self._alive()
        self.torque = dict.fromkeys(NAMES, 0)


def wait(cond, sec=8.0):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("timeout")


@pytest.fixture
def arm():
    """(드라이버, 팔로워 버스, 리더 버스). 시험이 오래 걸리지 않게 천천히 가는 속도만 높였다."""
    f, lead = FakeBus(), FakeBus()

    def configure():  # LeRobot의 configure처럼 끝나면서 힘을 켠다
        f.disable_torque()
        f.enable_torque()

    d = HardwareDriver(HardwareConfig(slow=60, gripper_gain=1),
                       lambda _: (SimpleNamespace(bus=f, configure=configure), SimpleNamespace(bus=lead)))
    d.open()
    wait(lambda: d.fault is None and d._leader_pos)
    yield d, f, lead
    f.dead = lead.dead = False
    d.close()


def beating(d, cond, sec=8.0):
    wait(lambda: d.step(0.02) or cond(), sec)


def test_connecting_only_reads(arm):
    d, f, _ = arm
    time.sleep(0.1)
    assert not d.powered and not any(f.torque.values()) and set(f.goal.values()) == {0} and f.moves == []
    d.set_target({"shoulder_pan": 20})
    time.sleep(0.1)
    assert f.moves == [], "힘이 꺼져 있으면 아무 명령도 보내지 않는다"


def test_power_on_does_not_jump(arm):
    d, f, _ = arm
    f.pos["elbow_flex"] = 2300
    d.power_on()
    assert d.powered and all(f.torque.values()) and d.fault is None
    assert f.pos["elbow_flex"] == 2300 and f.pos["shoulder_pan"] == 2000


def test_moves_slowly_and_returns_before_power_off(arm):
    d, f, _ = arm
    d.power_on()
    d.set_target({"shoulder_lift": 30.0})
    wait(lambda: d.arrived({"shoulder_lift": 30.0}))
    assert max(f.moves) <= 60 / 50 * 4095 / 360 + 1.5  # 한 주기에 움직일 수 있는 만큼
    d.power_off(now=False)
    wait(lambda: not d.powered)
    assert abs(f.pos["shoulder_lift"] - 2000) <= 2 and not any(f.torque.values())


def fold(f, wrist):
    for n, v in {"shoulder_lift": -87.0, "elbow_flex": 87.0, "wrist_flex": wrist, "wrist_roll": -8.0}.items():
        f.pos[n] = counts(n, v)


def test_resting_wrist_does_not_creep(arm):
    """실제 손목처럼 목표에 1.2도 못 미쳐 서고 힘이 빠지면 1도 내려가도, 스무 번 뒤에 같은 각도로 쉰다."""
    d, f, _ = arm
    fold(f, 61.45)
    move, limp = f._move, f.disable_torque

    def short():
        move()
        if f.torque["wrist_flex"]:
            f.pos["wrist_flex"] = f.goal["wrist_flex"] - counts("wrist_flex", 1.2) + 2000

    def sag(num_retry=0):
        if f.torque["wrist_flex"]:
            f.pos["wrist_flex"] += counts("wrist_flex", 1.0) - 2000
        limp(num_retry)

    f._move, f.disable_torque = short, sag
    rests = []
    for _ in range(20):
        d.power_on()
        d.power_off(now=False)
        wait(lambda: not d.powered)
        rests.append(units("wrist_flex", f.pos["wrist_flex"]))
    assert d.fault is None and max(rests) - min(rests) < 0.3 and abs(rests[-1] - 67.5) < 0.3, rests


def test_limp_when_the_folding_wrist_touches_the_floor(arm):
    d, f, _ = arm
    fold(f, 58.0)
    d.power_on()
    f.stuck.add("wrist_flex")
    d.power_off(now=False)
    wait(lambda: not d.powered)
    assert d.fault is None and abs(units("wrist_flex", f.pos["wrist_flex"]) - 58) < 0.2
    assert f.goal["wrist_flex"] < counts("wrist_flex", FOLDED_REST["wrist_flex"] + 1)


def test_returns_to_where_it_was_when_not_folded(arm):
    d, f, _ = arm
    f.pos["wrist_flex"] = counts("wrist_flex", 60.0)
    d.power_on()
    d.set_target({"wrist_flex": 40.0})
    wait(lambda: d.arrived({"wrist_flex": 40.0}))
    d.power_off(now=False)
    wait(lambda: not d.powered)
    assert abs(units("wrist_flex", f.pos["wrist_flex"]) - 60) < 0.2


def test_range_is_enforced(arm):
    d, f, _ = arm
    d.power_on()
    with pytest.raises(ValueError):
        d.check_target({"shoulder_pan": 60})
    d.set_target({"shoulder_pan": 90}, fast=True)
    wait(lambda: d.arrived({"shoulder_pan": 90}))
    wait(lambda: abs(d.read_position()["shoulder_pan"] - 45) < 0.2)


def test_folded_pose_can_be_saved_and_reached(arm):
    """접어 둔 팔은 캘리브레이션한 범위의 끝에 닿아 있다."""
    d, f, _ = arm
    f.pos["elbow_flex"] = 3003
    wait(lambda: d.read_position()["elbow_flex"] > 88)
    pose = {"elbow_flex": round(d.read_position()["elbow_flex"], 2)}
    validate_pose(pose, d.limits())
    d.power_on()
    d.check_target(pose)
    d.set_target(pose)
    wait(lambda: d.arrived(pose))
    assert f.goal["elbow_flex"] < 3000


def test_blocked_joint_stops_the_arm(arm):
    d, f, _ = arm
    d.power_on()
    f.stuck.add("shoulder_lift")
    d.set_target({"shoulder_lift": 70, "wrist_flex": 80}, fast=True)
    wait(lambda: d.fault)
    assert "어깨" in d.fault and d.powered
    held = d.read_command()
    d.set_target({"wrist_flex": 0})
    time.sleep(0.1)
    assert d.read_command() == held, "오류를 확인하기 전에는 새 목표를 받지 않는다"
    d.recover()
    assert d.fault is None and abs(d.read_command()["shoulder_lift"]) < 1


def test_teleop_aligns_signals_then_follows(arm):
    d, f, lead = arm
    d.power_on()
    lead.pos["elbow_flex"] = counts("elbow_flex", 40)
    wait(lambda: d.read_leader(0)["elbow_flex"] > 39)
    with pytest.raises(Refused, match="팔꿈치"):
        d.start_teleop()
    lead.pos["elbow_flex"] = counts("elbow_flex", 20)
    wait(lambda: d.read_leader(0)["elbow_flex"] < 21)
    d.step(0.02)
    d.start_teleop()
    assert not d.following
    beating(d, lambda: d.following)
    lead.pos["elbow_flex"] = counts("elbow_flex", 50)
    beating(d, lambda: d.read_position()["elbow_flex"] > 49)
    # 콘솔의 제어 루프가 멈추면 스스로 선다
    wait(lambda: d.fault, 2)
    assert d.mode == "hold" and d.powered


def test_lost_connection_needs_a_person(arm):
    d, f, _ = arm
    d.power_on()
    d.set_target({"wrist_flex": 60})
    f.dead = True
    wait(lambda: d.fault)
    f.dead = False
    wait(lambda: d._connected)
    sent = len(f.moves)
    time.sleep(0.1)
    assert d.fault and d.powered and max(f.moves[sent:] or [0]) <= 1, "다시 이어져도 하던 동작을 이어 가지 않는다"
    d.recover()
    assert d.fault is None


def test_console_flow(arm, tmp_path):
    d, f, _ = arm
    with pytest.raises(ValueError):
        Settings(robot_driver="real")
    app = create_app(Settings(data_dir=tmp_path, access_code=CODE), driver=d)
    d.open = lambda: None  # 이미 열려 있다
    with TestClient(app, headers=A) as api:
        assert api.get("/api/poses").json() == []
        api.post("/api/robot/claim", json={"name": "조작자"})
        pose = {"joints": {"shoulder_pan": 10}}
        assert "힘" in api.post("/api/robot/pose", json=pose).json()["detail"]
        assert api.post("/api/robot/power", json={"on": True}).status_code == 204
        assert api.post("/api/robot/pose", json=pose).status_code == 204
        assert api.post("/api/robot/release").status_code == 409
        wait(lambda: d.arrived(pose["joints"]))
        assert api.post("/api/robot/pose", json={"joints": {"shoulder_pan": 80}}).status_code == 422
        assert api.post("/api/robot/power", json={"on": False}).status_code == 204
        wait(lambda: not d.powered)
        assert api.post("/api/robot/release").status_code == 204
        api.post("/api/robot/claim", json={"name": "조작자"})
        api.post("/api/robot/power", json={"on": True})
    assert not d.powered, "콘솔을 끄면 내려놓고 힘을 끈다"
