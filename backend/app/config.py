from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import unquote

from pydantic import AfterValidator, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONSOLE_")

    data_dir: Path = Path("data")
    # 기본은 SQLite. MySQL(RDS)로 바꿀 때: pip install pymysql 후 mysql+pymysql://...
    database_url: str | None = None
    robot_driver: Literal["sim", "real"] = "sim"
    robot_name: str | None = None
    # robot_driver가 real일 때만 쓴다. 뜻은 hardware.py의 HardwareConfig에 적혀 있다.
    follower_port: str = "/dev/so101_follower"
    leader_port: str = "/dev/so101_leader"
    follower_id: str = "follower"
    leader_id: str = "leader"
    # 예: {"top": "/dev/cam_top", "wrist": "/dev/cam_wrist"}
    cameras: dict[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,19}$")], str] = {}
    # ACT를 RunPod GPU에서 학습할 때 쓴다. Hugging Face는 `hf auth login`으로 로그인해 둔 것을 쓴다.
    runpod_api_key: SecretStr | None = None
    pan_limit: float = Field(45, gt=0, le=120)
    fast_speed: float = Field(90, gt=0, le=180)
    gripper_gain: float = Field(2.5, ge=1, le=4)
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

    @model_validator(mode="after")
    def _real_robot_needs_code(self):
        if self.robot_driver == "real" and self.access_code is None:
            raise ValueError("실제 로봇을 연결할 때는 CONSOLE_ACCESS_CODE를 꼭 정해야 해요.")
        return self

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'console.db'}"
