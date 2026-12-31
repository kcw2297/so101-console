from pathlib import Path
from typing import Annotated
from urllib.parse import unquote

from pydantic import AfterValidator, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONSOLE_")

    data_dir: Path = Path("data")
    # 기본은 SQLite. MySQL(RDS)로 바꿀 때: pip install pymysql 후 mysql+pymysql://...
    database_url: str | None = None
    robot_driver: str = "sim"
    robot_name: str = "SO-101 (가상)"
    record_fps: int = 30
    telemetry_hz: int = 20
    # 이 시간 동안 점유자의 연결이 끊겨 있으면 제어 권한을 자동으로 거둔다.
    control_lease_sec: float = 15.0
    static_dir: Path | None = None
    # 인터넷에 공개할 때 정한다. 보기는 누구나, 로봇 조작과 데이터 변경은 이 코드를 아는 사람만.
    access_code: str | None = Field(None, min_length=12)
    # 모든 화면 위에 보여 줄 안내 문구. 예: 개인 학습 프로젝트라는 설명
    # CloudFormation은 한글을 물음표로 바꾸므로, URL 인코딩한 값도 받는다.
    notice: Annotated[str, AfterValidator(unquote)] | None = None
    # 처음 켤 때 예시 데이터셋, 학습, 에이전트를 만들어 둔다.
    seed_demo: bool = False

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'console.db'}"
