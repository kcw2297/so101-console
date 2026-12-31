"""카메라가 있는 기록, RunPod에 맡기는 ACT 학습, 그 모델의 실행. 외부 서비스는 모두 가짜다."""

import json
import sqlite3
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.act_training as act_training
from app.act import ActPlayer
from app.act_training import ActTrainer
from app.cameras import DHT, Cameras, clean_jpeg
from app.config import Settings
from app.db import make_engine
from app.joints import NAMES
from app.main import create_app
from app.robot import HOME, SimDriver
from app.runpod import RunPod

A = {"X-Client-Id": "client-aaaa"}
CODE = "correct-horse-battery"


def wait(cond, sec=10.0):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        if value := cond():
            return value
        time.sleep(0.02)
    raise AssertionError("timeout")


class FakeCameras(Cameras):
    def __init__(self):
        super().__init__({"top": "", "wrist": ""})
        self.on, self.count = True, 0

    def open(self): ...

    def latest(self, name):
        self.count += 1
        return f"{name}{self.count}".encode() if self.on else None


class FakeHub:
    def __init__(self):
        self.report = None

    def token(self):
        return "hf_x"

    def user(self):
        return "me"

    def progress(self, repo):
        return self.report

    def download(self, repo, folder):
        for step in (500, 1000):
            d = folder / f"step_{step:06d}"
            d.mkdir(parents=True)
            (d / "model.safetensors").touch()
            (d / "config.json").touch()


class FakeRunPod:
    """RunPod의 HTTP 응답을 흉내 낸다."""

    def __init__(self):
        self.pods, self.created, self.deletes = {}, [], 0

    def handle(self, r: httpx.Request) -> httpx.Response:
        assert r.headers["authorization"] == "Bearer key"
        path = r.url.path
        if path == "/v2/catalog/gpus":
            gpu = {"id": "g", "name": "A5000", "manufacturer": "NVIDIA", "memory": 24, "secure": True, "community": True,
                   "price": {"secure": 0.27, "community": 0.2}, "availability": "HIGH"}
            return httpx.Response(200, json={"gpus": [gpu | {"id": "big", "price": {"secure": 0.9}}, gpu,
                                                      gpu | {"id": "small", "memory": 8},
                                                      gpu | {"id": "none", "availability": "NONE"}]})
        if path == "/v2/pods":
            self.created.append(json.loads(r.content))
            self.pods["p1"] = "RUNNING"
            return httpx.Response(201, json={"id": "p1", "status": "PROVISIONING", "cost": 0.27})
        pod = path.rsplit("/", 1)[1]
        if pod not in self.pods:
            return httpx.Response(404, json={})
        if r.method == "DELETE":
            self.deletes += 1
            del self.pods[pod]
            return httpx.Response(204)
        return httpx.Response(200, json={"id": pod, "status": self.pods[pod]})


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(act_training, "POLL_SEC", 0.02)
    monkeypatch.setattr(ActTrainer, "unavailable", lambda self: None)

    async def export(self, job_id, job, stop):  # LeRobot 변환은 따로 시험한다
        self._write_config(self.folder(job_id), job["config"])
        self._remember(job_id, dataset_repo="me/data", model_repo="me/act")

    monkeypatch.setattr(ActTrainer, "_export", export)
    hub, pod, cams = FakeHub(), FakeRunPod(), FakeCameras()

    def make():
        trainer = ActTrainer(make_engine(f"sqlite:///{tmp_path / 'console.db'}"), tmp_path, None, hub, RunPod("key", httpx.MockTransport(pod.handle)))
        return create_app(Settings(data_dir=tmp_path), cameras=cams, act=trainer)

    return make, hub, pod, cams


def record(api, cams, frames=70):
    api.post("/api/robot/claim", json={"name": "조작자"})
    api.post("/api/robot/teleop", json={"on": True})
    assert api.post("/api/record/start", json={"dataset": "d", "instruction": "x"}).status_code == 204
    robot = api.app.state.robot
    wait(lambda: len(robot.recording.state) >= frames)


def add_job(api, **extra):
    return api.post("/api/training", json={"name": "act", "kind": "act", "dataset_id": 1, "grades": ["NONE"], "gpu": "g",
                                           "steps": 1000, "batch_size": 8, "learning_rate": 1e-5, **extra})


def job(api):
    return api.get("/api/training").json()[0]


def test_recording_keeps_pictures_with_joints(world):
    make, _, _, cams = world
    with TestClient(make(), headers=A) as api:
        record(api, cams, 40)
        api.post("/api/record/finish")
        assert api.post("/api/record/save").status_code == 201
        data = api.get("/api/episodes/1/frames").json()
        assert data["cameras"] == ["top", "wrist"]
        n = len(data["state"])
        shots = [api.get(f"/api/episodes/1/images/wrist/{i}").content for i in (0, 30, n - 1)]
        assert all(s.startswith(b"wrist") for s in shots) and len(set(shots)) == 3
        assert api.get(f"/api/episodes/1/images/wrist/{n}").status_code == 404
        assert api.get("/api/episodes/1/images/other/0").status_code == 404
        # 카메라가 끊기면 기록을 끝내고 이유를 알려 준다. 그때까지의 프레임은 남는다.
        record(api, cams, 5)
        cams.on = False
        rec = api.app.state.robot.recording
        wait(lambda: rec.phase == "review")
        assert "카메라" in rec.problem and len(rec.images["top"]) == len(rec.state)
        api.post("/api/record/discard")
        assert api.post("/api/record/start", json={"dataset": "d", "instruction": "x"}).status_code == 409


def test_pictures_need_access_code(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, access_code=CODE), cameras=FakeCameras())
    with TestClient(app, headers=A) as api:
        assert api.get("/api/cameras/top").status_code == 403
        assert api.get("/api/episodes/1/images/top/0").status_code == 403
        assert api.get("/api/cameras/top", headers={"X-Access-Code": CODE}).status_code == 200


def test_camera_jpeg_is_completed():
    raw = b"\xff\xd8\xff\xdb\x00\x02\xff\xda\x00\x02abc\xff\xd9" + b"\0" * 9
    assert clean_jpeg(raw) == b"\xff\xd8\xff\xdb\x00\x02" + DHT + b"\xff\xda\x00\x02abc\xff\xd9"
    assert clean_jpeg(clean_jpeg(raw)) == clean_jpeg(raw)
    assert clean_jpeg(raw[:-11]) is None


def test_act_training_runs_on_rented_gpu(world, tmp_path):
    make, hub, pod, cams = world
    with TestClient(make(), headers=A) as api:
        record(api, cams)
        api.post("/api/record/finish")
        api.post("/api/record/save")
        assert [g["id"] for g in api.get("/api/gpus").json()["gpus"]] == ["g", "big"]
        assert add_job(api, gpu=None).status_code == 422
        assert add_job(api).status_code == 201
        wait(lambda: pod.created)
        body = pod.created[0]
        assert body["restarts"] == {"policy": "NEVER", "terminateOnExit": True} and body["stopAt"]
        assert json.loads(body["env"]["JOB"])["dataset_repo"] == "me/data"
        hub.report = {"phase": "train", "rows": [{"step": 10, "loss": 2.0, "elapsed": 1}]}
        wait(lambda: api.get("/api/training/1/metrics").json())
        assert "hf_x" not in api.get("/api/training").text
    # 콘솔이 꺼져도 GPU 서버는 계속 학습하고, 다시 켜지면 새로 빌리지 않고 이어서 지켜본다
    assert pod.pods and pod.deletes == 0
    with TestClient(make(), headers=A) as api:
        assert job(api)["status"] == "training"
        hub.report = {**hub.report, "code": 0, "tail": []}
        wait(lambda: job(api)["status"] == "completed")
        assert job(api)["checkpoints"] == [500, 1000]
    assert len(pod.created) == 1 and not pod.pods


@pytest.mark.parametrize("end", ["stop", "crash", "vanish"])
def test_rented_gpu_is_always_returned(world, end):
    make, hub, pod, cams = world
    with TestClient(make(), headers=A) as api:
        record(api, cams)
        api.post("/api/record/finish")
        api.post("/api/record/save")
        add_job(api)
        wait(lambda: pod.pods)
        if end == "stop":
            assert api.post("/api/training/1/stop").status_code == 204
        elif end == "crash":
            hub.report = {"phase": "train", "rows": [], "code": 1, "tail": ["CUDA out of memory"]}
        else:
            pod.pods.clear()
        wait(lambda: job(api)["status"] in ("stopped", "failed"))
        assert job(api)["status"] == ("stopped" if end == "stop" else "failed") and not pod.pods
        if end == "crash":
            assert "out of memory" in job(api)["error"]


def test_old_database_gets_new_columns(tmp_path):
    db = tmp_path / "console.db"
    make_engine(f"sqlite:///{db}").dispose()
    with sqlite3.connect(db) as c:
        c.execute("ALTER TABLE training_jobs DROP COLUMN kind")
        c.execute("ALTER TABLE training_jobs DROP COLUMN remote")
    make_engine(f"sqlite:///{db}").dispose()
    with sqlite3.connect(db) as c:
        assert {"kind", "remote"} <= {r[1] for r in c.execute("PRAGMA table_info(training_jobs)")}


class SlowPolicy:
    """맡긴 뒤 몇 프레임이 지나야 답이 오는 모델. 동작 값에 '몇 번째 프레임을 위한 것인지'를 담는다."""

    fps = 30

    def __init__(self, delay):
        self.delay, self.frame, self.pending = delay, 0, None

    def request(self, state):
        assert self.pending is None
        self.pending = self.frame

    def result(self):
        if self.pending is None or self.frame - self.pending < self.delay:
            return None
        start, self.pending = self.pending, None
        out = np.tile(np.array([HOME[n] for n in NAMES], np.float32), (100, 1))
        out[:, 0] = (start + np.arange(100)) / 10
        return out, 50.0


def test_chunks_join_without_a_gap():
    policy, driver = SlowPolicy(6), SimDriver()
    player, targets = ActPlayer(policy), []
    driver.set_target = lambda t, fast=False: targets.append(t["shoulder_pan"])
    for policy.frame in range(400):
        player._frame(driver)
    steps = np.diff(targets)
    # 첫 묶음은 로봇이 멈춰서 기다린 만큼 늦게 시작하므로, 그다음 묶음에서 한 번 따라잡는다.
    assert len(targets) > 390 and np.sum(np.abs(steps - 0.1) > 1e-3) <= 1, "묶음이 바뀌는 곳에서도 시간 축이 이어진다"


def test_act_refuses_a_far_start():
    policy, driver = SlowPolicy(1), SimDriver()
    driver.needs_power = True
    driver._pos["elbow_flex"] = 0.0
    player = ActPlayer(policy)
    with pytest.raises(ValueError, match="팔꿈치"):
        for policy.frame in range(5):
            player._frame(driver)
