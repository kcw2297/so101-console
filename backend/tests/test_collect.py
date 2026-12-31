"""자동 수집: 휴지를 찾아 시연을 옮겨 실행하고, 판정해서 저장한다. 휴지와 카메라는 가짜다."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from test_real_data import A, FakeCameras, wait
from test_warp import FPS, make_demo

from app.collect import DEEPER, INTO_BOX, PICK_BELOW, Judge, load_demos
from app.config import Settings
from app.db import Dataset, Episode, make_engine
from app.joints import NAMES
from app.kinematics import polar, tool
from app.main import create_app
from app.robot import SimDriver
from app.storage import write_episode
from app.warp import MOUTH, SQUEEZE_SEC, TWIST_SEC

ADDED = int(TWIST_SEC * FPS) + int(SQUEEZE_SEC * FPS)  # 손목을 돌리고 꽉 쥐느라 늘어난 프레임


class World:
    """바닥의 휴지 하나. 그리퍼가 그 자리에서 닫히면 따라오고, 열리면 떨어진다."""

    def __init__(self, driver, spot):
        self.driver, self.spot, self.box, self.held_now = driver, np.array(spot), np.array([0.45, 0.03]), False
        self.demo_spot = np.array(spot) - (0.02, 0.03)
        self.glare = np.zeros(2)

    def locate(self, jpeg, q):
        return self.demo_spot if jpeg == b"w" else self.spot  # 시연 파일의 화면은 b"w"다

    def core(self, jpeg, q):
        return self.spot + self.glare  # 비친 빛이 섞인 테두리의 가운데와 다를 수 있다

    def locate_box(self, jpeg, q):
        return np.array([0.45, 0.0]) if jpeg == b"w" else self.box

    def held(self, jpeg):
        q = np.array([self.driver.read_position()[n] for n in NAMES])
        if q[5] > 25:
            self.held_now = False
        elif self.spot is not None and np.hypot(*(tool(q)[:2, 3] - self.spot)) < 0.02 and tool(q)[2, 3] < 0.06:
            self.held_now = True
        return self.held_now


def write(tmp_path, count=2):
    demo = make_demo()
    n = len(demo.action)
    engine = make_engine(f"sqlite:///{tmp_path / 'console.db'}")
    with Session(engine) as s:
        d = Dataset(name="tissue", source="sim", fps=FPS)
        for i in range(count):
            rel = f"datasets/tissue/episode_{i:06d}.parquet"
            write_episode(tmp_path / rel, i, FPS, demo.state.tolist(), demo.action.tolist(),
                          {"top": [b"t"] * n, "wrist": [b"w"] * n})
            d.episodes.append(Episode(index=i, instruction="휴지를 상자에", frames=n, duration=n / FPS, path=rel))
        s.add(d)
        s.commit()
    engine.dispose()
    return demo


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr("app.runtime.CONTROL_HZ", 240)  # 가상 시간은 dt로 흐르므로 아래에서 빨리 돌린다
    demo = write(tmp_path)
    driver = SimDriver()
    start = dict(zip(NAMES, map(float, demo.action[0]), strict=True))
    driver._pos, driver._target = dict(start), dict(start)
    world = World(driver, demo.spot + (0.02, 0.03))
    app = create_app(Settings(data_dir=tmp_path), driver=driver, cameras=FakeCameras(), eyes=world)
    robot = app.state.robot
    tick = robot.tick  # 한 번에 네 주기씩
    robot.tick = lambda dt: [tick(1 / 60) for _ in range(4)] and None
    with TestClient(app) as api:
        api.headers.update(A)
        api.post("/api/robot/claim", json={"name": "나"})
        yield api, world, demo


def finish(api):
    wait(lambda: api.get("/api/runs?kind=collect").json(), 60)
    return api.get("/api/runs?kind=collect").json()[0]


def test_collects_a_good_episode(lab):
    api, world, demo = lab
    assert api.get("/api/collect?dataset_id=1").json()["demos"] == 2
    assert api.post("/api/collect/start", json={"dataset_id": 1}).status_code == 204
    run = finish(api)
    assert run["status"] == "completed", run
    e = wait(lambda: [e for e in api.get("/api/datasets/1/episodes").json() if e["index"] == 2])[0]
    assert (e["grade"], e["tags"], e["instruction"]) == ("GOOD", ["자동 시연"], "휴지를 상자에"), e
    assert abs(e["duration"] - (len(demo.action) + ADDED) / FPS) < 0.5
    frames = api.get(f"/api/episodes/{e['id']}/frames").json()
    assert np.hypot(*(tool(np.array(frames["state"][demo.grasp + ADDED - 6]))[:2, 3] - world.spot)) < DEEPER + 0.005
    dropped = tool(np.array(frames["state"][demo.release + ADDED]))[:2, 3] - tool(demo.state[demo.release])[:2, 3]
    assert np.hypot(*(dropped - (0, 0.03) - INTO_BOX)) < 0.01  # 상자가 옮겨진 만큼 옮겨 놓는다
    # 스스로 만든 것은 다시 본보기로 쓰지 않는다
    assert api.get("/api/collect?dataset_id=1").json() == {
        "demos": 2, "counts": {"자동 시연": {"good": 1, "all": 1}, "모델 실행": {"good": 0, "all": 0}}}


def test_miss_is_saved_as_bad(lab):
    api, world, demo = lab
    world.held = lambda jpeg: False
    api.post("/api/collect/start", json={"dataset_id": 1})
    assert finish(api)["log"][-1]["text"] == "휴지를 집지 못했어요."
    assert wait(lambda: api.get("/api/collect?dataset_id=1").json()["counts"]["자동 시연"]["all"]) == 1


@pytest.mark.parametrize(("spot", "why"), [(None, "휴지를 찾지 못했어요"), ((0.6, 0.0), "너무 멀어요")])
def test_does_not_move_when_unsure(lab, spot, why):
    api, world, demo = lab
    world.spot = None if spot is None else np.array(spot)
    api.post("/api/collect/start", json={"dataset_id": 1})
    run = finish(api)
    assert run["status"] == "failed" and why in run["message"]
    assert len(api.get("/api/datasets/1/episodes").json()) == 2


@pytest.mark.parametrize(("wrong", "text"), [(4, "상자 위에서 놓았어요"), (2, "볼 때마다 달라요")])
def test_a_few_wrong_looks(lab, wrong, text):
    """네 번에 한 번 엉뚱한 곳을 봐도 되지만, 절반이 그러면 멈춘다."""
    api, world, _ = lab
    count = iter(range(10**6))
    world.locate = lambda jpeg, q: world.demo_spot if jpeg == b"w" else world.spot + (0.05 * (next(count) % wrong == 0), 0)
    api.post("/api/collect/start", json={"dataset_id": 1})
    run = finish(api)
    assert text in run["log"][-1]["text"] + (run["message"] or ""), run


def test_looks_again_from_above(lab):
    """멀리서 3cm 틀리게 보였어도, 휴지 위에서 다시 보고 제자리에서 집는다."""
    api, world, demo = lab
    right, start = world.spot.copy(), tool(demo.action[0])[:3, 3]

    def locate(jpeg, q):
        if jpeg == b"w":
            return world.demo_spot
        return right - (0.03, 0) if np.linalg.norm(tool(q)[:3, 3] - start) < 0.03 else right

    world.locate = locate
    api.post("/api/collect/start", json={"dataset_id": 1})
    run = finish(api)
    assert [x["text"] for x in run["log"] if "다르게" in x["text"]] == [
        "휴지 위에서 3.0cm 다르게 보여요", "휴지 위에서 0.0cm 다르게 보여요", "집기 직전 높이에서 0.0cm 다르게 보여요",
        "두 손가락 사이에서 0mm 다르게 보여요"], run
    assert "상자 위에서 놓았어요" in run["log"][-1]["text"]


def test_looks_around_for_it(lab):
    """시작 자세에서 안 보여도 받침을 돌려서 찾는다."""
    api, world, demo = lab
    start = demo.action[0]

    def locate(jpeg, q):
        if jpeg == b"w":
            return world.demo_spot
        return None if np.abs(q - start)[:5].max() < 5 else world.spot

    world.locate = locate
    api.post("/api/collect/start", json={"dataset_id": 1})
    run = finish(api)
    assert "안 보여서 다른 자세에서 찾아봐요" in [x["text"] for x in run["log"]], run
    assert "상자 위에서 놓았어요" in run["log"][-1]["text"], run


def test_bright_core_goes_between_the_fingers(lab):
    """비친 빛이 섞여 테두리의 가운데가 틀려도, 가장 밝은 곳을 두 손가락 사이에 둔다."""
    api, world, demo = lab
    world.glare = np.array([0.005, 0.008])
    core = world.spot + world.glare
    api.post("/api/collect/start", json={"dataset_id": 1})
    run = finish(api)
    assert "두 손가락 사이에서 0mm 다르게 보여요" in [x["text"] for x in run["log"]], run
    e = wait(lambda: [e for e in api.get("/api/datasets/1/episodes").json() if e["index"] == 2])[0]
    q = np.array(api.get(f"/api/episodes/{e['id']}/frames").json()["state"][demo.grasp + ADDED - 6])
    a = np.radians(polar(tool(q)[:2, 3])[1])
    at = (core - tool(q)[:2, 3]) @ np.array([[np.cos(a), np.sin(a)], [np.sin(a), -np.cos(a)]])
    assert np.abs(at - MOUTH).max() < 0.002, run


def test_needs_to_see_the_box(lab):
    api, world, _ = lab
    world.box = None
    api.post("/api/collect/start", json={"dataset_id": 1})
    assert "상자를 찾지 못했어요" in finish(api)["message"]


def test_stop_discards(lab):
    api, *_ = lab
    api.post("/api/collect/start", json={"dataset_id": 1})
    wait(lambda: api.app.state.robot.recording and api.app.state.robot.recording.state)
    api.post("/api/robot/stop")
    assert finish(api)["status"] == "stopped"
    assert api.app.state.robot.recording is None and len(api.get("/api/datasets/1/episodes").json()) == 2


def carry(j, demo, held, start=None, end=None):
    """집는 순간부터 시연을 따라가며 held(프레임)의 답을 Judge에 넣는다."""
    for i in range(demo.grasp if start is None else start, end or len(demo.state), 4):
        j.look(i / FPS, held(i), demo.state[i])
    return j.verdict()


def test_judge_needs_the_box():
    demo = make_demo()
    over = tool(demo.state[demo.release])[:2, 3]
    assert carry(Judge(over), demo, lambda i: i < demo.release)[0] == "GOOD"
    far = carry(Judge(over + (0.0, 0.2)), demo, lambda i: i < demo.release)
    assert far[0] == "BAD" and "놓쳤어요" in far[1]
    assert "놓지 않고" in carry(Judge(over), demo, lambda i: True, end=demo.release)[1]
    # 놓고 돌아와 바닥 가까이에서 닫을 때 앞이 희어도 다시 집은 것이 아니다
    j = Judge(over)
    carry(j, demo, lambda i: i < demo.release)
    j.look(len(demo.state) / FPS, True, demo.state[demo.grasp])
    assert j.verdict()[0] == "GOOD"


def test_judge_wants_it_held_from_the_floor():
    demo = make_demo()
    over = tool(demo.state[demo.release])[:2, 3]
    high = next(i for i in range(demo.grasp, demo.release) if tool(demo.state[i])[2, 3] > PICK_BELOW)
    # 빈손으로 흰 상자 위를 지나거나, 바닥의 휴지 위에서 닫기만 한 경우
    assert "집지 못했어요" in carry(Judge(over), demo, lambda i: i < demo.release, high)[1]
    assert "집지 못했어요" in carry(Judge(over), demo, lambda i: i < demo.grasp + 6)[1]


def test_skips_a_demo_with_a_second_try(tmp_path):
    demo = make_demo()
    twice = demo.action.copy()
    twice[70:85, 5] = 5  # 한 번 헛집은 시연
    for i, a in enumerate((demo.action, twice)):
        write_episode(tmp_path / f"{i}.parquet", i, FPS, a.tolist(), a.tolist(), {"wrist": [b"w"] * len(a)})
    eyes = World(None, demo.spot)
    assert [d.path.stem for d in load_demos([tmp_path / "0.parquet", tmp_path / "1.parquet"], FPS, eyes)] == ["0"]
