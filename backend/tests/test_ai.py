import json
import sys
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.expr import Expr, ExprError
from app.main import create_app
from app.plan import Graph, PlanTask, check
from app.robot import HOME, SimDriver
from app.runtime import RobotRuntime
from app.seed import simulate
from app.storage import write_episode
from app.train import main as train

A = {"X-Client-Id": "client-aaaa"}
CODE = "correct-horse-battery"


def wait(cond, sec=40.0):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        if value := cond():
            return value
        time.sleep(0.05)
    raise AssertionError("timeout")


@pytest.fixture
def api(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, seed_demo=True)), headers=A) as c:
        yield c


def job(api, job_id=1):
    return next(j for j in api.get("/api/training").json() if j["id"] == job_id)


def graph(blocks: dict, edges: list) -> Graph:
    return Graph.model_validate({
        "blocks": [{"id": i, "x": 0, "y": 0, "data": d} for i, d in blocks.items()],
        "edges": [{"source": a, "exit": x, "target": b} for a, x, b in edges],
    })


class Sim:
    """실제 시간을 기다리지 않고 런타임을 돌린다."""

    def __init__(self):
        self.finished = []
        self.r = RobotRuntime(SimDriver(), 30, 15)
        self.r.on_finished = self.finished.append
        self.r.claim("a", "조작자")

    def run(self, g: Graph, seconds=60.0):
        assert check(g, {1}, set()) == []
        self.r.start_task("a", PlanTask("t", 1, g, {1: {**HOME, "shoulder_pan": 40}}, {}))
        self.advance(seconds)

    def advance(self, seconds):
        for _ in range(int(seconds * 60)):
            self.r.tick(1 / 60)


# ---- 학습과 추론 --------------------------------------------------------
def test_trained_policy_repeats_the_demonstration(tmp_path):
    """손실이 줄었는지가 아니라, 학습한 모델이 로봇을 시연처럼 움직이는지 확인한다."""
    from app.policy import Policy
    from app.tasks import PolicyTask

    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.parquet"
        write_episode(p, i, 30, *simulate(i * 9.7, 9.7, 30))
        paths.append(str(p))
    (tmp_path / "config.json").write_text(json.dumps({
        "episodes": paths, "fps": 30, "steps": 2000, "batch_size": 64, "learning_rate": 1e-3,
        "save_every": 1000, "seed": 1}))
    train(tmp_path)
    rows = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["val_loss"] < rows[0]["val_loss"] / 5
    assert sorted(p.name for p in tmp_path.glob("step_*")) == ["step_001000.npz", "step_002000.npz"]

    sim = Sim()
    sim.r.start_task("a", PolicyTask("t", Policy(tmp_path / "step_002000.npz"), 18, HOME))
    pans, grips = [], []
    for _ in range(18 * 60):
        sim.advance(1 / 60)
        pos = sim.r.driver.read_position()
        pans.append(pos["shoulder_pan"])
        grips.append(pos["gripper"])
    # 왼쪽에서 집어 오른쪽에 놓는 동작을 두 바퀴째에도 한다
    for half in (slice(0, 540), slice(540, None)):
        assert min(pans[half]) < -15 and max(pans[half]) > 15
        assert min(grips[half]) < 30 and max(grips[half]) > 50


def test_training_queue_runs_and_stops(api):
    body = {"name": "긴 학습", "dataset_id": 1, "grades": ["GOOD"], "steps": 20000, "save_every": 500}
    long_id = api.post("/api/training", json=body).json()["id"]
    queued_id = api.post("/api/training", json={**body, "name": "대기"}).json()["id"]
    assert api.post(f"/api/training/{queued_id}/stop").status_code == 204
    assert job(api, queued_id)["status"] == "stopped"
    wait(lambda: job(api)["status"] == "completed")
    assert job(api)["checkpoints"] == [1000, 2000, 3000]
    assert len(api.get("/api/training/1/metrics").json()) == 100
    wait(lambda: job(api, long_id)["checkpoints"])
    assert api.post(f"/api/training/{long_id}/stop").status_code == 204
    wait(lambda: job(api, long_id)["status"] == "stopped")
    assert api.post(f"/api/training/{long_id}/stop").status_code == 409
    assert api.post("/api/training", json={**body, "grades": ["BAD"]}).status_code == 422


def test_failed_training_reports_reason_and_queue_continues(api, tmp_path):
    wait(lambda: job(api)["status"] == "completed")
    body = {"name": "x", "dataset_id": 1, "grades": ["GOOD"], "steps": 100, "save_every": 100}
    file = tmp_path / "datasets/example_pick_and_place/episode_000002.parquet"
    file.rename(file.with_suffix(".bak"))
    bad = api.post("/api/training", json=body).json()["id"]
    assert wait(lambda: job(api, bad)["error"])
    file.with_suffix(".bak").rename(file)
    ok = api.post("/api/training", json=body).json()["id"]
    wait(lambda: job(api, ok)["status"] == "completed")


def test_inference_is_exclusive_and_recorded(api):
    wait(lambda: job(api)["status"] == "completed")
    go = {"job_id": 1, "step": 3000, "seconds": 30}
    assert api.post("/api/inference/start", json=go).status_code == 409  # 권한이 없으면 안 된다
    api.post("/api/robot/claim", json={"name": "조작자"})
    assert api.post("/api/inference/start", json={**go, "step": 77}).status_code == 404
    assert api.post("/api/inference/start", json=go).status_code == 204
    for path, body in [("robot/teleop", {"on": True}), ("robot/pose", {"joints": HOME}), ("robot/release", None),
                       ("inference/start", go), ("plans/1/run", None), ("task/pause", {"on": True})]:
        assert api.post(f"/api/{path}", json=body).status_code == 409, path
    robot = api.app.state.robot
    wait(lambda: abs(robot.driver.read_position()["shoulder_pan"]) > 5)
    api.post("/api/robot/stop")
    assert robot.task is None
    run = wait(lambda: api.get("/api/runs?kind=policy").json())[0]
    assert run["status"] == "stopped" and run["seconds"] > 0


# ---- 에이전트 ----------------------------------------------------------
def test_plan_branches_repeats_and_keeps_variables():
    sim = Sim()
    sim.run(graph(
        {"s": {"type": "start", "repeat": 3}, "v": {"type": "set", "name": "x", "expr": "round * 2"},
         "c": {"type": "condition", "expr": "x > 4"}, "p": {"type": "pose", "pose_id": 1},
         "g": {"type": "gripper", "value": 80}, "e": {"type": "end"}},
        [("s", "out", "v"), ("v", "out", "c"), ("c", "true", "p"), ("c", "false", "g"), ("p", "out", "e"),
         ("g", "out", "e")]))
    done = sim.finished[0]
    assert (done.status, done.message) == ("completed", None)
    assert [x["block"] for x in done.task.log] == ["s", "v", "c", "g", "e", "s", "v", "c", "g", "e", "s", "v", "c", "p", "e"]
    assert abs(sim.r.driver.read_position()["shoulder_pan"] - 40) < 2


def test_plan_pauses_between_blocks_only():
    sim = Sim()
    g = graph({"s": {"type": "start"}, "p": {"type": "pose", "pose_id": 1}, "w": {"type": "wait", "seconds": 1},
               "e": {"type": "end"}}, [("s", "out", "p"), ("p", "out", "w"), ("w", "out", "e")])
    sim.run(g, 0.2)
    sim.r.pause_task("a", True)
    sim.advance(5)
    # 이동은 끝까지 마치고, 다음 블록 앞에서 멈춘다
    assert abs(sim.r.driver.read_position()["shoulder_pan"] - 40) < 2
    assert sim.r.snapshot("a")["task"]["waiting"] and sim.r.task.block == "w"
    sim.r.pause_task("a", False)
    sim.advance(2)
    assert sim.finished[0].status == "completed"


def test_wait_until_times_out_and_fail_end():
    sim = Sim()
    sim.run(graph({"s": {"type": "start"}, "u": {"type": "until", "expr": "gripper > 90", "seconds": 1},
                   "e": {"type": "end"}, "f": {"type": "end", "result": "fail"}},
                  [("s", "out", "u"), ("u", "met", "e"), ("u", "timeout", "f")]), 3)
    assert sim.finished[0].status == "failed" and sim.r.task is None and sim.r.fault is None


def test_runtime_error_names_the_block():
    sim = Sim()
    sim.run(graph({"s": {"type": "start"}, "v": {"type": "set", "name": "x", "expr": "1 / (round - 1)"},
                   "e": {"type": "end"}}, [("s", "out", "v"), ("v", "out", "e")]), 1)
    assert "변수 설정" in sim.finished[0].message and "0으로" in sim.finished[0].message


def test_check_finds_problems():
    def found(blocks, edges):
        return " ".join(p["message"] for p in check(graph(blocks, edges), {1}, set()))

    s, e, w = {"type": "start"}, {"type": "end"}, {"type": "wait"}
    assert "하나 있어야" in found({"e": e}, [])
    assert "이어 주세요" in found({"s": s, "e": e}, [])
    assert "되돌아가는" in found({"s": s, "a": w, "b": w, "e": e}, [("s", "out", "a"), ("a", "out", "b"), ("b", "out", "a")])
    assert "이어지지 않은" in found({"s": s, "a": w, "e": e}, [("s", "out", "e"), ("a", "out", "e")])
    assert "없는 블록" in found({"s": s, "e": e}, [("s", "nope", "e")])
    line = [("s", "out", "a"), ("a", "out", "e")]
    assert "모르는 변수" in found({"s": s, "a": {"type": "set", "name": "x", "expr": "y"}, "e": e}, line)
    assert "바꿀 수 없어요" in found({"s": s, "a": {"type": "set", "name": "gripper", "expr": "1"}, "e": e}, line)
    assert "포즈를 골라" in found({"s": s, "a": {"type": "pose", "pose_id": 9}, "e": e}, line)
    assert "모델을 골라" in found({"s": s, "a": {"type": "policy"}, "e": e}, line)


@pytest.mark.parametrize("source", [
    "__import__('os').system('id')", "x.__class__", "x[0]", "lambda: 1", "2 ** 99", "'a' * 9", "open('x')",
    "min(1)", "f(1)", "1 if 1 else 2", "[1]", "(", "1" * 300, "1e99", "abs(1, 2)", "min(*[1,2])",
])
def test_expression_rejects_everything_else(source):
    with pytest.raises(ExprError):
        Expr(source)


def test_expression_values():
    v = {"gripper": 60.0, "n": 2}
    assert Expr("gripper > 50 and n < 3")(v) is True
    assert Expr("not (0 < n < 2) or abs(-n) == 9")(v) is True
    assert Expr("min(n, 5) + max(1, 3) * 2 - 7 % 4")(v) == 5
    with pytest.raises(ExprError):
        Expr("missing")(v)


def test_plan_edit_conflict_and_lock(api):
    p = api.get("/api/plans/1").json()
    url = "/api/plans/1"
    first = api.put(url, json={**p, "name": "바꿈"})
    assert first.json()["version"] == p["version"] + 1
    assert api.put(url, json={**p, "name": "늦은 저장"}).status_code == 409
    assert api.post("/api/plans", json={"name": "바꿈", "graph": p["graph"]}).status_code == 409
    wait(lambda: job(api)["status"] == "completed")
    assert api.get(url).json()["problems"] == []
    api.post("/api/robot/claim", json={"name": "조작자"})
    assert api.post(f"{url}/run").status_code == 204
    assert api.put(url, json=first.json()).status_code == 409
    assert api.delete(url).status_code == 409
    api.post("/api/robot/stop")
    assert wait(lambda: api.get("/api/runs?kind=plan&plan_id=1").json())[0]["status"] == "stopped"
    assert api.delete(url).status_code == 204


def test_access_code_guards_every_change(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, access_code=CODE)), headers=A) as c:
        assert c.get("/api/datasets").status_code == 200
        assert c.get("/api/access").json() == {"required": True, "granted": False}
        changes = [(m, r.path) for r in c.app.routes for m in getattr(r, "methods", None) or () if m not in ("GET", "HEAD")]
        paths = c.app.openapi()["paths"]
        changes += [(m, p) for p, ops in paths.items() for m in ops if m != "get"]
        assert len(changes) > 15
        for method, path in changes:
            for headers in ({}, {"X-Access-Code": "틀린 코드".encode().hex()}):
                assert c.request(method, path.replace("{", "").replace("}", ""), headers=headers).status_code == 403
        good = {"X-Access-Code": CODE}
        assert c.get("/api/access", headers=good).json()["granted"]
        assert c.post("/api/robot/claim", json={"name": "조작자"}, headers=good).status_code == 204


def test_train_module_does_not_import_server():
    import subprocess
    out = subprocess.run([sys.executable, "-c", "import app.train, sys; print('fastapi' in sys.modules)"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
