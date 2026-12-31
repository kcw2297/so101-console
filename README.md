# SO-101 Console

로봇팔 SO-101을 조종하고, 시연을 기록해 검수하고, 그 데이터로 모델을 학습해 다시 로봇을 움직여 보는 학습용 웹 콘솔입니다.
**가상 로봇**이 들어 있어 로봇팔이 없어도 처음부터 끝까지 따라 할 수 있고, Jetson에 설치하면 **실제 SO-101**로 같은 일을 합니다.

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
    D --> REAL[HardwareDriver<br/>전용 스레드 50Hz]
    CAM[카메라 2대<br/>JPEG 그대로] --> RT
    API --> Q[학습 대기열]
    API --> DB[(SQLite)]
  end
  Q -- 별도 프로세스 --> TR[app.train]
  PQ[(에피소드 Parquet)] --> TR --> CK[(체크포인트)] --> T
  PQ -- "LeRobot v3" --> HF[(Hugging Face)] <--> GPU[RunPod<br/>ACT 학습]
  HF --> CK
  API --> PQ
  UI -- "HTTP: 명령" --> API
  API -- "WebSocket: 상태 20Hz" --> UI
```

| 개념 | 볼 곳 (`backend/app/`) | 생각해 볼 질문 |
| --- | --- | --- |
| 제어 권한 | `runtime.py` `claim`, `_expire_owner` | 조작하던 사람의 연결이 끊기면 로봇은 어떻게 되나? |
| 텔레오퍼레이션 | `runtime.py` `tick` | 화면(20Hz), 제어(60Hz), 기록(30fps) 주기는 왜 다른가? |
| 가상과 실제 로봇 | `robot.py` `RobotDriver` | 둘을 같은 코드로 다루려면 어디를 나눠야 하나? |
| 실제 팔의 안전 | `hardware.py` | 힘을 켜는 순간 팔이 튀지 않게 하려면 무엇을 먼저 해야 하나? |
| 카메라 | `cameras.py` | 화면을 풀지 않고 저장하면 무엇이 좋아지나? |
| GPU 빌려 쓰기 | `act_training.py`, `pod_train.py` | 콘솔이 꺼진 사이에도 비용이 새지 않게 하려면? |
| ACT 추론 | `act.py`, `act_worker.py` | 추론이 50ms 걸려도 로봇이 멈칫하지 않게 하려면? |
| 에피소드 저장 | `storage.py`, `main.py` `persist` | 저장이 실패하면 방금 한 시연은 사라지나? |
| 학습 대기열 | `training.py` | 학습이 무거워도 로봇 제어가 밀리지 않게 하려면? |
| 모방 학습 | `policy.py`, `train.py` | 왜 한 프레임이 아니라 1초치 동작을 한꺼번에 예측하나? |
| 에이전트 | `plan.py`, `tasks.py` | 일시정지는 왜 블록과 블록 사이에서만 되나? |
| 계산식 | `expr.py` | 사용자가 적은 식을 `eval`로 계산하면 무엇이 위험한가? |

`backend/tests/`에는 위 규칙이 하나씩 테스트로 적혀 있어, 읽기 시작하기 좋습니다.

## 학습 모델에 대해

| | 작은 모델 | ACT |
| --- | --- | --- |
| 보는 것 | 최근 1.2초의 관절 상태 | 카메라 화면과 지금 관절 상태 |
| 한 번에 예측 | 1초 | 100프레임 (약 3.3초) |
| 학습하는 곳 | 콘솔이 켜진 서버 | RunPod GPU |
| 코드 | numpy로 순전파와 역전파를 직접 적음 | LeRobot |

작은 모델은 카메라를 보지 않아 물건이 다른 곳에 있으면 따라가지 못합니다. 구조를 배우고 가상 로봇으로 전체 흐름을 해 보기 위한 것입니다.

## 실제 SO-101 연결하기 (Jetson)

무거운 학습은 밖으로 보내고, 로봇 옆에서 꼭 해야 하는 일만 Jetson에 남깁니다.

| 하는 일 | 어디서 | Jetson을 아끼는 방법 |
| --- | --- | --- |
| 제어 | Jetson, 전용 스레드 | 화면이나 저장이 느려져도 밀리지 않게 따로 돈다 |
| 카메라 | Jetson | USB 카메라의 JPEG를 풀지 않고 저장하고 전달한다 |
| LeRobot 변환 | Jetson, 별도 프로세스 | 기록할 때가 아니라 학습을 추가할 때 한다 |
| ACT 학습 | RunPod | 끝나면 서버를 지운다 |
| ACT 추론 | Jetson GPU, 별도 프로세스 | 실행할 때만 메모리에 올린다 |

LeRobot으로 두 팔을 캘리브레이션해 두었고, `/dev/so101_follower`, `/dev/so101_leader`, `/dev/cam_top`, `/dev/cam_wrist`로 장치 이름을 고정해 둔 상태에서 시작합니다.

```bash
deploy/jetson.sh          # 설치하고 켜기. 새 버전으로 바꿀 때도 같다
deploy/jetson.sh key      # ACT를 학습하려면: RunPod API 키 넣기
```

**안전 규칙** (`hardware.py`, 시험은 `tests/test_hardware.py`)
- 콘솔을 켜도 힘은 들어오지 않습니다. 화면에서 `힘 켜기`를 누른 사람이 있어야 하고, 그 순간의 자세로 버팁니다.
- 속도와 범위를 늘 제한하고, 관절이 목표를 따라가지 못하면 그 자리에 멈춥니다.
- 힘을 끄거나 콘솔을 끄면 처음 자세로 천천히 돌아간 뒤에 힘을 뺍니다.
- 소프트웨어의 안전장치입니다. 움직이는 동안에는 전원을 끌 수 있는 사람이 팔 옆에 있어야 합니다.

**ACT 학습과 비용:** `학습`에서 ACT와 GPU를 고르면 시간당 가격과 최대 비용을 보여 주고, 확인한 뒤에만 빌립니다. 학습이 끝나거나 실패하면 콘솔이 서버를 지웁니다. 콘솔이 꺼져 있어도 학습이 끝나면 서버가 스스로 지워지고, 늦어도 시간 제한에는 멈춥니다. 데이터셋과 모델은 자기 Hugging Face 계정의 **비공개** 저장소로 오가고, Hugging Face 토큰이 학습 서버에 전달됩니다.

**화면 바꿔 배우기:** 학습할 때 켜면 화면을 조금씩 돌리고, 밀고, 밝기를 바꿔 가며 배웁니다. 카메라가 조금 틀어져도 덜 흔들리지만, 시연에 없던 물건 자리를 새로 배우지는 못합니다.

**자동 수집** (`collect.py`): 손목 카메라로 휴지와 상자를 찾아, 사람의 시연을 그 자리로 옮겨 실행합니다. 집기 전에 휴지 위와 집기 직전 높이까지 다녀오며 자리를 다시 보고 고칩니다. 들고 있던 시간과 놓은 자리로 성공을 판정해 좋음이나 나쁨으로 저장하고, 모은 데이터로 다시 학습합니다. 둘 중 하나라도 못 찾거나 팔이 닿지 않으면 집으러 가지 않습니다. 한 번마다 사람이 시작하고 휴지를 되돌려 놓습니다. 실제 팔에서는 11번째 시도에서 처음 성공했고, 성공률은 아직 재지 않았습니다. `vision.py`의 카메라 보정값과 색 기준은 이 로봇, 흰 휴지, 주황색 상자에 맞춘 값이라 다른 환경에서는 다시 맞춰야 합니다.

이미 LeRobot으로 녹화한 데이터셋은 콘솔로 가져올 수 있습니다: `python -m app.lerobot_io import <폴더>`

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
| `CONSOLE_ROBOT_DRIVER` | `sim` | `real`이면 실제 SO-101. 접속 코드가 꼭 있어야 한다 |
| `CONSOLE_CAMERAS` | 없음 | `{"top":"/dev/cam_top"}`처럼 이름과 장치. 화면은 접속 코드가 있어야 보인다 |
| `CONSOLE_RUNPOD_API_KEY` | 없음 | ACT를 RunPod에서 학습할 때 |

그 밖의 로봇 설정(속도, 회전 범위, 포트)은 `config.py`에 있습니다.

## 아직 안 되는 것

- 지시문을 이해하는 모델(VLA) 학습. 지금의 ACT는 지시문을 쓰지 않습니다.
- 사용자 계정은 없습니다. 접속 코드 하나를 함께 씁니다.
- 에이전트에서 다른 로봇이나 외부 시스템과 메시지를 주고받는 블록.

## 출처

로봇 3D 모델은 [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)의 SO-101 URDF이며 Apache-2.0 라이선스입니다(`frontend/public/so101/LICENSE`).
