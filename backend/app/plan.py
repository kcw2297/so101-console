"""에이전트: 블록을 이어 만든 작업 순서(계획)를 검사하고 실행한다.

계획은 앞으로만 흐른다. 되돌아가는 선을 허용하지 않고 반복은 시작 블록에서 정하므로,
모든 계획은 언젠가 끝난다.
"""

from collections.abc import Iterator
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from .act import ActPolicy
from .expr import MAX_LENGTH, Expr, ExprError
from .joints import NAMES
from .policy import Policy
from .robot import RobotDriver
from .tasks import Task, TaskFailed

Formula = Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_LENGTH)]
Seconds = Annotated[float, Field(ge=0.1, le=600)]
Id = Annotated[str, StringConstraints(min_length=1, max_length=40)]


class Start(BaseModel):
    type: Literal["start"]
    repeat: int = Field(1, ge=1, le=100)


class End(BaseModel):
    type: Literal["end"]
    result: Literal["success", "fail"] = "success"


class MovePose(BaseModel):
    type: Literal["pose"]
    pose_id: int | None = None


class Gripper(BaseModel):
    type: Literal["gripper"]
    value: float = Field(0, ge=0, le=100)


class Wait(BaseModel):
    type: Literal["wait"]
    seconds: Seconds = 1


class WaitUntil(BaseModel):
    type: Literal["until"]
    expr: Formula = ""
    seconds: Seconds = 10


class Condition(BaseModel):
    type: Literal["condition"]
    expr: Formula = ""


class SetVariable(BaseModel):
    type: Literal["set"]
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=30)] = ""
    expr: Formula = ""


class RunPolicy(BaseModel):
    type: Literal["policy"]
    job_id: int | None = None
    step: int | None = None
    seconds: Seconds = 10


Data = Annotated[Start | End | MovePose | Gripper | Wait | WaitUntil | Condition | SetVariable | RunPolicy,
                 Field(discriminator="type")]


class Block(BaseModel):
    id: Id
    x: float = Field(ge=-1e5, le=1e5)
    y: float = Field(ge=-1e5, le=1e5)
    data: Data


class Edge(BaseModel):
    source: Id
    exit: Id
    target: Id


class Graph(BaseModel):
    blocks: list[Block] = Field(max_length=100)
    edges: list[Edge] = Field(max_length=200)


LABEL = {"start": "시작", "end": "끝", "pose": "포즈로 이동", "gripper": "그리퍼", "wait": "기다리기",
         "until": "조건까지 기다리기", "condition": "조건", "set": "변수 설정", "policy": "모델 실행"}
EXIT_LABEL = {"out": "다음", "true": "참", "false": "거짓", "met": "만족", "timeout": "시간 초과"}
BUILTIN = {*NAMES, "round"}


def exits(data: Data) -> tuple[str, ...]:
    match data.type:
        case "end":
            return ()
        case "condition":
            return ("true", "false")
        case "until":
            return ("met", "timeout")
    return ("out",)


def check(graph: Graph, pose_ids: set[int], checkpoints: set[tuple[int, int]]) -> list[dict]:
    """실행하기 전에 찾을 수 있는 문제를 모두 찾는다. 빈 목록이면 실행할 수 있다."""
    problems: list[dict] = []

    def bad(block: str | None, message: str) -> None:
        problems.append({"block": block, "message": message})

    blocks = {b.id: b for b in graph.blocks}
    if len(blocks) != len(graph.blocks):
        return [{"block": None, "message": "같은 id를 가진 블록이 있어요."}]
    starts = [b for b in graph.blocks if b.data.type == "start"]
    if len(starts) != 1:
        bad(None, "시작 블록이 하나 있어야 해요.")
    if not any(b.data.type == "end" for b in graph.blocks):
        bad(None, "끝 블록이 하나 이상 있어야 해요.")

    links: dict[str, dict[str, str]] = {i: {} for i in blocks}
    for e in graph.edges:
        if e.source not in blocks or e.target not in blocks or e.exit not in exits(blocks[e.source].data):
            bad(None, "없는 블록에 이어진 선이 있어요.")
        elif blocks[e.target].data.type == "start":
            bad(e.target, "시작 블록으로는 돌아갈 수 없어요. 반복은 시작 블록의 횟수로 정해요.")
        elif e.exit in links[e.source]:
            bad(e.source, "한 출구에는 선을 하나만 이을 수 있어요.")
        else:
            links[e.source][e.exit] = e.target

    for b in graph.blocks:
        for x in exits(b.data):
            if x not in links[b.id]:
                bad(b.id, f"'{EXIT_LABEL[x]}' 출구를 다른 블록에 이어 주세요.")

    # 시작에서 갈 수 있는 블록과, 되돌아오는 선을 함께 찾는다.
    done: set[str] = set()
    if len(starts) == 1:
        path: list[tuple[str, Iterator[str]]] = [(starts[0].id, iter(links[starts[0].id].values()))]
        on_path = {starts[0].id}
        while path:
            here, rest = path[-1]
            nxt = next(rest, None)
            if nxt is None:
                path.pop()
                on_path.discard(here)
                done.add(here)
            elif nxt in on_path:
                bad(here, "앞의 블록으로 되돌아가는 선이 있어요. 반복은 시작 블록의 횟수로 정해요.")
            elif nxt not in done:
                on_path.add(nxt)
                path.append((nxt, iter(links[nxt].values())))
        for b in graph.blocks:
            if b.id not in done and b.id != starts[0].id:
                bad(b.id, "시작에서 이어지지 않은 블록이에요.")

    known = BUILTIN | {b.data.name for b in graph.blocks if b.data.type == "set"}
    for b in graph.blocks:
        d = b.data
        if d.type == "pose" and d.pose_id not in pose_ids:
            bad(b.id, "이동할 포즈를 골라 주세요.")
        if d.type == "policy" and (d.job_id, d.step) not in checkpoints:
            bad(b.id, "실행할 모델을 골라 주세요.")
        if d.type == "set":
            if not (d.name.isidentifier() and d.name.isascii()):
                bad(b.id, "변수 이름은 영문자로 시작하고 영문, 숫자, _만 쓸 수 있어요.")
            elif d.name in BUILTIN:
                bad(b.id, f"{d.name}은 로봇 상태를 읽는 이름이라 바꿀 수 없어요.")
        if d.type in ("until", "condition", "set"):
            if not d.expr:
                bad(b.id, "식을 적어 주세요.")
                continue
            try:
                missing = Expr(d.expr).names - known
            except ExprError as e:
                bad(b.id, str(e))
            else:
                if missing:
                    bad(b.id, f"모르는 변수예요: {', '.join(sorted(missing))}")
    return problems


class PlanTask(Task):
    kind = "plan"
    can_pause = True

    def __init__(self, title: str, plan_id: int, graph: Graph, poses: dict[int, dict[str, float]],
                 policies: dict[tuple[int, int], Policy | ActPolicy]) -> None:
        super().__init__(title)
        self.plan_id = plan_id
        self.blocks = {b.id: b.data for b in graph.blocks}
        self.links = {(e.source, e.exit): e.target for e in graph.edges}
        self.exprs = {i: Expr(d.expr) for i, d in self.blocks.items() if getattr(d, "expr", "")}
        self.poses, self.policies = poses, policies
        self.start_id = next(i for i, d in self.blocks.items() if d.type == "start")
        self.repeat = self.blocks[self.start_id].repeat
        self.round = 1
        self.block = self.start_id
        self.waiting = False  # 일시정지를 눌러 블록 사이에서 실제로 멈춰 있는 상태
        self.variables: dict[str, float | bool] = {}

    def close(self) -> None:
        for p in self.policies.values():
            p.close()

    def snapshot(self) -> dict:
        return {**super().snapshot(), "plan_id": self.plan_id, "block": self.block, "round": self.round,
                "repeat": self.repeat, "waiting": self.waiting,
                "variables": {k: v if isinstance(v, bool) else round(v, 3) for k, v in self.variables.items()}}

    def _note(self, text: str) -> None:
        if len(self.log) < 1000:
            self.log.append({"t": round(self.elapsed, 1), "block": self.block, "round": self.round, "text": text})

    def _value(self, driver: RobotDriver) -> float | bool:
        try:
            return self.exprs[self.block]({**self.variables, **driver.read_position(), "round": self.round})
        except ExprError as e:
            raise TaskFailed(str(e)) from e

    def steps(self, driver: RobotDriver) -> Iterator[None]:
        for self.round in range(1, self.repeat + 1):
            self.block = self.start_id
            while (data := self.blocks[self.block]).type != "end":
                # 움직이는 도중이 아니라 블록과 블록 사이에서만 멈춘다.
                self.waiting = self.paused
                while self.paused:
                    yield
                self.waiting = False
                label = LABEL[data.type]
                try:
                    out, text = yield from self._run(driver, data)
                except TaskFailed as e:
                    self._note(f"{label}: 실패")
                    raise TaskFailed(f"{label} 블록에서 멈췄어요. {e}") from e
                self._note(f"{label}{': ' + text if text else ''}")
                yield
                self.block = self.links[(self.block, out)]
            self._note("끝: " + ("성공" if data.result == "success" else "실패"))
            if data.result == "fail":
                raise TaskFailed("실패로 끝나는 블록에 도착했어요.")

    def _run(self, driver: RobotDriver, data: Data) -> Iterator[None]:
        """블록 하나를 실행하고 (나갈 출구, 기록에 남길 말)을 돌려준다."""
        match data.type:
            case "start":
                return "out", f"{self.round}/{self.repeat}회"
            case "pose":
                yield from self.move_to(driver, self.poses[data.pose_id])
            case "gripper":
                yield from self.move_to(driver, {"gripper": data.value})
                return "out", f"{data.value:.0f}%"
            case "wait":
                until = self.elapsed + data.seconds
                while self.elapsed < until:
                    yield
                return "out", f"{data.seconds:g}초"
            case "until":
                until = self.elapsed + data.seconds
                while not self._value(driver):
                    if self.elapsed >= until:
                        return "timeout", "시간 초과"
                    yield
                return "met", "만족"
            case "condition":
                ok = bool(self._value(driver))
                return ("true", "참") if ok else ("false", "거짓")
            case "set":
                value = self.variables[data.name] = self._value(driver)
                return "out", f"{data.name} = {value if isinstance(value, bool) else round(value, 3)}"
            case "policy":
                yield from self.play(driver, self.policies[(data.job_id, data.step)], data.seconds)
                return "out", f"{data.seconds:g}초"
        return "out", ""
