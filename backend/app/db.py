from datetime import UTC, datetime

from sqlalchemy import JSON, Engine, ForeignKey, String, Text, UniqueConstraint, create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Pose(Base):
    __tablename__ = "poses"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    joints: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=now)


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    source: Mapped[str] = mapped_column(String(16))  # sim | real
    fps: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(default=now)
    episodes: Mapped[list["Episode"]] = relationship(
        back_populates="dataset", order_by="Episode.index", cascade="all, delete-orphan"
    )


class Episode(Base):
    __tablename__ = "episodes"
    __table_args__ = (UniqueConstraint("dataset_id", "index"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    index: Mapped[int]
    instruction: Mapped[str] = mapped_column(Text)
    tags: Mapped[list] = mapped_column(JSON, default=list)
    frames: Mapped[int]
    duration: Mapped[float]
    path: Mapped[str] = mapped_column(String(255))
    grade: Mapped[str | None] = mapped_column(String(16))  # GOOD | UNCERTAIN | BAD | None(미검수)
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=now)
    dataset: Mapped[Dataset] = relationship(back_populates="episodes")


class TrainingJob(Base):
    __tablename__ = "training_jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    episode_ids: Mapped[list] = mapped_column(JSON)  # 만들 때 고정한다. 나중에 검수가 바뀌어도 기록은 그대로다.
    grades: Mapped[list] = mapped_column(JSON)
    steps: Mapped[int]
    batch_size: Mapped[int]
    learning_rate: Mapped[float]
    save_every: Mapped[int]
    kind: Mapped[str] = mapped_column(String(16), default="small", server_default="small")  # small(이 서버) | act(RunPod)
    remote: Mapped[dict | None] = mapped_column(JSON)  # act일 때: GPU, 시간 제한, 서버 id, 저장소, 지금 단계
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued | training | completed | stopped | failed
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=now)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    dataset: Mapped[Dataset] = relationship()


class Plan(Base):
    __tablename__ = "plans"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    graph: Mapped[dict] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(default=1)
    updated_at: Mapped[datetime] = mapped_column(default=now, onupdate=now)
    # 두 사람이 같은 계획을 고치면 나중 저장이 앞의 것을 덮어쓰지 않고 거부된다.
    __mapper_args__ = {"version_id_col": version}


class Run(Base):
    """추론이나 에이전트를 한 번 실행한 기록."""

    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))  # policy | plan
    title: Mapped[str] = mapped_column(String(160))
    plan_id: Mapped[int | None]
    status: Mapped[str] = mapped_column(String(16))  # completed | stopped | failed
    message: Mapped[str | None] = mapped_column(Text)
    seconds: Mapped[float]
    log: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(default=now)


class Activity(Base):
    __tablename__ = "activities"
    id: Mapped[int] = mapped_column(primary_key=True)
    message: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(default=now)


def _add_columns(engine: Engine) -> None:
    """예전 버전이 만든 표에 나중에 생긴 열을 더한다. create_all은 이미 있는 표를 건드리지 않는다."""
    have = {c["name"] for c in inspect(engine).get_columns("training_jobs")}
    with engine.begin() as c:
        if "kind" not in have:
            c.execute(text("ALTER TABLE training_jobs ADD COLUMN kind VARCHAR(16) NOT NULL DEFAULT 'small'"))
        if "remote" not in have:
            c.execute(text("ALTER TABLE training_jobs ADD COLUMN remote JSON"))


def make_engine(url: str) -> Engine:
    engine = create_engine(url, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _fk(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    _add_columns(engine)
    return engine
