import time
from urllib.parse import quote

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.robot import HOME, SimDriver
from app.runtime import Conflict, RobotRuntime

A = {"X-Client-Id": "client-aaaa"}
B = {"X-Client-Id": "client-bbbb"}
REC = {"dataset": "tissue_v1", "instruction": "휴지를 상자에 넣기"}


@pytest.fixture
def api(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as c:
        yield c


def wait(cond, sec=5.0):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("timeout")


def record(api, headers=A, frames=5):
    assert api.post("/api/record/start", json=REC, headers=headers).status_code == 204
    robot = api.app.state.robot
    wait(lambda: len(robot.recording.state) >= frames)
    assert api.post("/api/record/finish", headers=headers).status_code == 204


def take_control(api):
    assert api.post("/api/robot/claim", json={"name": "조작자"}, headers=A).status_code == 204
    assert api.post("/api/robot/teleop", json={"on": True}, headers=A).status_code == 204


def test_only_owner_can_move_but_anyone_can_stop(api):
    pose = {"joints": {"shoulder_pan": 40}}
    assert api.post("/api/robot/pose", json=pose, headers=A).status_code == 409
    api.post("/api/robot/claim", json={"name": "조작자"}, headers=A)
    assert api.post("/api/robot/claim", json={"name": "다른 사람"}, headers=B).status_code == 409
    assert api.post("/api/robot/pose", json=pose, headers=B).status_code == 409
    assert api.post("/api/robot/pose", json=pose, headers=A).status_code == 204
    robot = api.app.state.robot
    wait(lambda: robot.driver.read_position()["shoulder_pan"] > 5)
    assert api.post("/api/robot/stop", headers=B).status_code == 204
    assert robot.driver.read_target()["shoulder_pan"] < 40


def test_pose_out_of_range_is_rejected(api):
    api.post("/api/robot/claim", json={"name": "조작자"}, headers=A)
    for joints in ({"shoulder_pan": 999}, {"nope": 1}):
        assert api.post("/api/robot/pose", json={"joints": joints}, headers=A).status_code == 422
    assert api.app.state.robot.driver.read_target() == HOME


def test_record_save_and_review(api, tmp_path):
    take_control(api)
    record(api)
    assert api.post("/api/robot/release", headers=A).status_code == 409  # 검토 중에는 놓지 못한다
    saved = api.post("/api/record/save", headers=A)
    assert saved.status_code == 201
    assert api.post("/api/record/save", headers=A).status_code == 409  # 두 번 저장되지 않는다
    record(api)
    assert api.post("/api/record/save", headers=A).json()["index"] == 1

    table = pq.read_table(tmp_path / "datasets/tissue_v1/episode_000001.parquet")
    assert set(table["episode_index"].to_pylist()) == {1}
    eps = api.get(f"/api/datasets/{saved.json()['dataset_id']}/episodes").json()
    assert eps[1]["frames"] == table.num_rows
    assert len(api.get(f"/api/episodes/{eps[1]['id']}/frames").json()["state"]) == table.num_rows

    url = f"/api/episodes/{eps[0]['id']}/review"
    assert api.put(url, json={"grade": "BAD", "reason": " "}, headers=A).status_code == 422
    assert api.put(url, json={"grade": "BAD", "reason": "떨어뜨림"}, headers=A).json()["reason"] == "떨어뜨림"
    assert api.put(url, json={"grade": "GOOD", "reason": "떨어뜨림"}, headers=A).json()["reason"] is None


def test_failed_save_keeps_recording(api, monkeypatch):
    take_control(api)
    record(api)
    monkeypatch.setattr("app.main.write_episode", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    assert api.post("/api/record/save", headers=A).status_code == 500
    assert api.get("/api/datasets").json() == []
    monkeypatch.undo()
    assert api.post("/api/record/save", headers=A).status_code == 201


def test_dataset_name_cannot_escape_folder(api):
    take_control(api)
    assert api.post("/api/record/start", json={**REC, "dataset": "../x"}, headers=A).status_code == 422


def test_telemetry_hides_client_id(api):
    api.post("/api/robot/claim", json={"name": "조작자"}, headers=A)
    with api.websocket_connect("/ws?client_id=client-bbbb") as ws:
        text = ws.receive_text()
    assert '"mine":false' in text.replace(" ", "")
    assert "client-aaaa" not in text


def test_lost_owner_stops_robot_and_keeps_frames():
    t = [0.0]
    r = RobotRuntime(SimDriver(), fps=30, lease_sec=15, clock=lambda: t[0])

    def advance(sec):
        for _ in range(int(sec * 60)):
            t[0] += 1 / 60
            r.tick(1 / 60)

    r.connect("a")
    r.claim("a", "조작자")
    r.set_teleop("a", True)
    r.start_recording("a", "d", "x", [])
    advance(60)
    assert r.owner and r.teleop_elapsed is not None  # 연결돼 있으면 오래 걸려도 유지
    r.disconnect("a")
    advance(14)
    assert r.owner
    advance(2)
    assert r.owner is None and r.teleop_elapsed is None
    assert r.recording.phase == "review" and abs(len(r.recording.state) - 75 * 30) < 40
    # 다음 사람이 권한을 가져와 남은 기록을 정리할 수 있다
    r.claim("b", "다른 사람")
    r.discard_recording("b")
    assert r.recording is None


def test_speed_limit():
    d = SimDriver()
    d.set_target({"shoulder_pan": 100})
    d.step(0.05)
    assert d.read_position()["shoulder_pan"] <= 90 * 0.05 + 1e-9


def test_pose_rejected_during_teleop():
    r = RobotRuntime(SimDriver(), 30, 15)
    r.claim("a", "조작자")
    r.set_teleop("a", True)
    with pytest.raises(Conflict):
        r.run_pose("a", HOME)


def test_notice_is_optional(tmp_path):
    text = "개인 학습 프로젝트"
    for given, shown in ((None, None), (text, text), (quote(text), text)):
        with TestClient(create_app(Settings(data_dir=tmp_path, notice=given))) as c:
            assert c.get("/api/robot").json()["notice"] == shown
