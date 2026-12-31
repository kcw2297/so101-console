"""RunPod의 GPU 서버 안에서 도는 학습 스크립트. 콘솔이 이 파일을 통째로 보내 실행한다.

콘솔의 다른 코드를 쓰지 않는다. 데이터셋은 Hugging Face에서 받고, 진행 상황과 체크포인트를
Hugging Face에 올린다. 이 프로세스가 끝나면 서버는 스스로 지워진다(terminateOnExit).
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

JOB = json.loads(os.environ["JOB"])
OUT = Path("/tmp/train")
# 이미지에 든 PyTorch 2.8은 LeRobot 0.7.1을 불러오다 멈춘다. Jetson과 같은 버전으로 맞춘다.
TORCH = ["torch==2.14.1", "torchvision==0.29.1", "--index-url", "https://download.pytorch.org/whl/cu126"]
CHECK = "import torch, lerobot.scripts.lerobot_train; x = torch.ones(8, 8, device='cuda'); print(torch.__version__, (x @ x).sum().item())"
# 화면을 조금씩 밀고 돌리고 밝기를 바꿔 보여 준다. 카메라가 살짝 움직여도 팔과 물건의 관계를 보고 움직이게.
AUGMENT = {
    "shift": {"weight": 3.0, "type": "RandomAffine",
              "kwargs": {"degrees": [-4.0, 4.0], "translate": [0.08, 0.08], "scale": [0.95, 1.05]}},
    "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.7, 1.3]}},
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.7, 1.3]}},
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.6, 1.4]}},
}
UPLOAD_SEC = 120  # Hugging Face는 저장 횟수를 시간당으로 제한한다

rows: list[dict] = []
tail: list[str] = []
phase = "install"


def command() -> list[str]:
    return [
        "lerobot-train", "--policy.type=act", "--policy.device=cuda", "--policy.push_to_hub=false",
        f"--dataset.repo_id={JOB['dataset_repo']}", "--dataset.video_backend=pyav",
        f"--output_dir={OUT}", "--job_name=act", f"--steps={JOB['steps']}", f"--batch_size={JOB['batch_size']}",
        f"--policy.optimizer_lr={JOB['learning_rate']}", f"--policy.optimizer_lr_backbone={JOB['learning_rate']}",
        f"--save_freq={JOB['save_every']}", f"--log_freq={JOB['log_every']}", f"--seed={JOB['seed']}",
        "--env_eval_freq=0", "--trackio.enable=false",
        *(["--dataset.image_transforms.enable=true", "--dataset.image_transforms.max_num_transforms=3",
           f"--dataset.image_transforms.tfs={json.dumps(AUGMENT)}"] if JOB.get("augment") else []),
    ]


def follow(line: str, started: float) -> None:
    """학습 기록 한 줄에서 손실을 읽는다. step은 1K처럼 줄여 찍히므로 몇 번째 기록인지로 센다."""
    if found := re.search(r"\bstep:\S+ .*?\bloss:([0-9.eE+-]+|nan|inf)", line):
        rows.append({"step": (len(rows) + 1) * JOB["log_every"], "loss": float(found[1]),
                     "elapsed": round(time.monotonic() - started, 1)})


def keep(line: str) -> None:
    """실패했을 때 보여 줄 마지막 몇 줄. 한 줄이 수천 자인 오류도 있어 잘라 둔다."""
    print(line, end="", flush=True)
    if line.strip():
        tail.append(line.rstrip()[:300])
        del tail[:-30]


def run(*command: str) -> int:
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        keep(line)
    return p.wait()


def prepare() -> int:
    """필요한 것을 설치하고, 학습 프로그램이 열리고 GPU가 계산하는지 먼저 확인한다."""
    pip = [sys.executable, "-m", "pip"]
    return (run(*pip, "uninstall", "-q", "-y", "torchaudio")  # 옛 PyTorch에 맞춰진 것이라 함께 둘 수 없다
            or run(*pip, "install", "-q", *TORCH)
            or run(*pip, "install", "-q", f"lerobot[training]=={JOB['lerobot']}")
            or run(sys.executable, "-c", CHECK))


def main() -> int:
    global phase
    code = prepare()
    if code:  # 무엇이 잘못됐는지 콘솔에 알리려면 이것은 있어야 한다
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import HfApi

    hub, repo, sent = HfApi(), JOB["model_repo"], set()
    hub.create_repo(repo, private=True, exist_ok=True)

    def report(**extra) -> None:
        body = {"phase": phase, "rows": rows, **extra}
        hub.upload_file(path_or_fileobj=json.dumps(body).encode(), path_in_repo="progress.json", repo_id=repo)

    def checkpoints() -> None:
        for folder in sorted((OUT / "checkpoints").glob("[0-9]*")):
            model = folder / "pretrained_model"
            # training_step.json은 모델을 다 쓴 뒤에 생긴다.
            if folder.is_symlink() or folder.name in sent or not (folder / "training_state/training_step.json").exists():
                continue
            hub.upload_folder(folder_path=model, path_in_repo=f"step_{int(folder.name):06d}", repo_id=repo)
            sent.add(folder.name)

    if code:
        report(code=code, tail=tail)
        return code
    phase = "train"
    report()
    started = time.monotonic()
    train = subprocess.Popen(command(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    done = threading.Event()

    def upload() -> None:
        while not done.wait(UPLOAD_SEC):
            try:
                checkpoints()
                report()
            except Exception as e:  # 잠깐 끊겨도 학습은 계속하고, 다음 차례에 다시 올린다
                print("upload failed:", e, flush=True)

    uploader = threading.Thread(target=upload)
    uploader.start()
    for line in train.stdout:
        keep(line)
        follow(line, started)
    code = train.wait()
    done.set()
    uploader.join()
    for wait in (0, 10, 60):
        time.sleep(wait)
        try:
            checkpoints()
            report(code=code, tail=tail if code else [])
            break
        except Exception as e:
            print("final upload failed:", e, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
