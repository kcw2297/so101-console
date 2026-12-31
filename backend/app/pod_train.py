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
    ]


def follow(line: str, started: float) -> None:
    """학습 기록 한 줄에서 손실을 읽는다. step은 1K처럼 줄여 찍히므로 몇 번째 기록인지로 센다."""
    if found := re.search(r"\bstep:\S+ .*?\bloss:([0-9.eE+-]+|nan|inf)", line):
        rows.append({"step": (len(rows) + 1) * JOB["log_every"], "loss": float(found[1]),
                     "elapsed": round(time.monotonic() - started, 1)})


def main() -> int:
    global phase
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"lerobot[training]=={JOB['lerobot']}"], check=True)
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
        print(line, end="", flush=True)
        tail.append(line.rstrip())
        del tail[:-30]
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
