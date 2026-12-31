# SO-101 Console

로봇팔 SO-101을 조종하고, 시연을 기록해 검수하고, 그 데이터로 모델을 학습해 다시 로봇을 움직여 보는 학습용 웹 콘솔입니다.
지금은 **가상 로봇**으로 움직이므로 로봇팔이 없어도 처음부터 끝까지 따라 할 수 있습니다.

![에이전트 화면](docs/agent.png)

| 기록과 검수 | 학습 |
| --- | --- |
| ![데이터셋 검수 화면](docs/datasets.png) | ![학습 화면](docs/training.png) |

## 실행

```bash
docker compose up --build     # http://localhost:8000
```

처음 켜면 예시 데이터셋, 학습, 에이전트가 하나씩 들어 있습니다.

Docker 없이 개발할 때는 터미널 두 개를 씁니다. [uv](https://docs.astral.sh/uv/)와 Node 22가 필요합니다.

```bash
cd backend && uv run uvicorn app.main:create_app --factory --reload    # API, :8000
cd frontend && npm install && npm run dev                              # 화면, http://localhost:5173
```

테스트: `cd backend && uv run pytest`

## 5분 따라 하기

1. **제어**에서 `제어 시작` → 슬라이더로 자세를 만들고 `포즈 실행`. 파란 그림자가 목표입니다.
2. 새 창을 하나 더 열어 보세요. 그 창은 보기만 되고, `정지`만 누를 수 있습니다.
3. **기록**에서 텔레오퍼레이션을 켜고 데이터셋 이름과 지시문을 적은 뒤 `Space`로 시작하고 끝냅니다.
4. **데이터셋**에서 재생하며 좋음, 애매함, 나쁨을 매깁니다.
5. **학습**에서 데이터셋과 등급을 골라 추가합니다. 3,000 step이 몇 초에서 몇십 초 걸립니다.
6. **추론**에서 체크포인트를 골라 실행합니다. 로봇이 시연을 따라 움직입니다.
7. **에이전트**에서 블록을 이어 "준비 자세로 가서, 모델을 실행하고, 그리퍼가 열려 있으면 닫기" 같은 순서를 만듭니다.

## 구조

```mermaid
flowchart LR
  UI[React 화면]
  subgraph 서버
    API[FastAPI] --> RT[RobotRuntime<br/>권한, 기록, 60Hz 제어 루프]
    RT --> T[작업: 추론, 에이전트]
    RT --> D{RobotDriver}
    D --> SIM[SimDriver]
    D -.다음.-> REAL[LeRobot 드라이버]
    API --> Q[학습 대기열]
    API --> DB[(SQLite)]
  end
  Q -- 별도 프로세스 --> TR[app.train]
  PQ[(에피소드 Parquet)] --> TR --> CK[(체크포인트)] --> T
  API --> PQ
  UI -- "HTTP: 명령" --> API
  API -- "WebSocket: 상태 20Hz" --> UI
```

| 개념 | 볼 곳 (`backend/app/`) | 생각해 볼 질문 |
| --- | --- | --- |
| 제어 권한 | `runtime.py` `claim`, `_expire_owner` | 조작하던 사람의 연결이 끊기면 로봇은 어떻게 되나? |
| 텔레오퍼레이션 | `runtime.py` `tick` | 화면(20Hz), 제어(60Hz), 기록(30fps) 주기는 왜 다른가? |
| 가상과 실제 로봇 | `robot.py` `RobotDriver` | 둘을 같은 코드로 다루려면 어디를 나눠야 하나? |
| 에피소드 저장 | `storage.py`, `main.py` `persist` | 저장이 실패하면 방금 한 시연은 사라지나? |
| 학습 대기열 | `training.py` | 학습이 무거워도 로봇 제어가 밀리지 않게 하려면? |
| 모방 학습 | `policy.py`, `train.py` | 왜 한 프레임이 아니라 1초치 동작을 한꺼번에 예측하나? |
| 에이전트 | `plan.py`, `tasks.py` | 일시정지는 왜 블록과 블록 사이에서만 되나? |
| 계산식 | `expr.py` | 사용자가 적은 식을 `eval`로 계산하면 무엇이 위험한가? |

`backend/tests/`에는 위 규칙이 하나씩 테스트로 적혀 있어, 읽기 시작하기 좋습니다.

## 학습 모델에 대해

numpy로 순전파와 역전파를 직접 적은 작은 신경망입니다. 최근 1.2초의 관절 상태를 보고 다음 1초의 목표를 한 번에 예측합니다. 동작 묶음으로 예측하는 점은 ACT와 같지만, **카메라와 지시문은 쓰지 않으므로** 물건이 다른 곳에 있으면 따라가지 못합니다. ACT나 VLA를 쓰려면 GPU와 LeRobot 학습으로 바꿔야 하고, 바꿀 곳은 `train.py`와 `policy.py`입니다.

## AWS에 올리기

AWS CLI에 로그인한 상태에서 실행합니다. 커밋된 코드만 올라갑니다.

```bash
CONSOLE_ACCESS_CODE=<12자 이상> deploy/deploy.sh                    # 끝나면 https 주소가 나온다
deploy/power.sh start                                             # 켜기 (stop, status도 가능)
aws cloudformation delete-stack --stack-name so101-console        # 모두 지우기
```

Elastic Beanstalk 서버 한 대(t4g.small)와 CloudFront를 만듭니다. 서버는 매일 밤 12시(한국 시간)에 저절로 꺼지고, 켜는 것은 직접 해야 합니다. 껐다 켜도 데이터는 남지만, 꺼져 있어도 디스크와 IP 주소 요금은 나옵니다. 데이터는 그 서버의 디스크에만 있어, 서버가 교체되면 예시만 남습니다.

자기 도메인을 쓰려면 us-east-1에서 ACM 인증서를 발급받아 `CONSOLE_DOMAIN`과 `CONSOLE_CERTIFICATE`(ARN)를 함께 주고, 도메인의 CNAME을 CloudFront 주소로 연결합니다.

`CONSOLE_ACCESS_CODE`를 정하면 보기는 누구나 할 수 있고, 로봇 조작과 데이터 변경은 코드를 넣은 사람만 할 수 있습니다. 정하지 않으면 누구나 조작할 수 있으므로 인터넷에 열 때는 꼭 정하세요.

| 환경 변수 | 기본값 | 뜻 |
| --- | --- | --- |
| `CONSOLE_ACCESS_CODE` | 없음 | 조작에 필요한 접속 코드 (12자 이상) |
| `CONSOLE_NOTICE` | 없음 | 모든 화면 위에 보여 줄 안내 문구 |
| `CONSOLE_SEED_DEMO` | `false` | 비어 있을 때 예시 만들기 |
| `CONSOLE_DATA_DIR` | `data` | 에피소드, 체크포인트, SQLite 위치 |
| `CONSOLE_DATABASE_URL` | SQLite | 다른 DB를 쓸 때의 주소 |

## 아직 안 되는 것

- 실제 로봇과 카메라 연결. `robot.py`에 드라이버를 추가해야 합니다.
- 에피소드는 열 이름만 LeRobot과 같은 Parquet입니다. LeRobot v3로 바로 학습하려면 변환이 필요합니다.
- 사용자 계정은 없습니다. 접속 코드 하나를 함께 씁니다.
- 에이전트에서 다른 로봇이나 외부 시스템과 메시지를 주고받는 블록.

## 출처

로봇 3D 모델은 [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)의 SO-101 URDF이며 Apache-2.0 라이선스입니다(`frontend/public/so101/LICENSE`).
