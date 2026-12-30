"""학습 프로세스. `python -m app.train <작업 폴더>`로 따로 실행된다.

콘솔과 다른 프로세스라서 학습이 무거워도 60Hz 제어 루프가 밀리지 않고, 죽어도 콘솔은 살아 있다.
작업 폴더의 config.json을 읽고, metrics.jsonl과 step_*.npz를 쓴다.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from .joints import NAMES
from .policy import Mlp, normalize, offsets, save_checkpoint
from .storage import read_episode


def samples(state: np.ndarray, action: np.ndarray, fps: int, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """한 에피소드를 (최근 상태, 앞으로의 동작) 쌍으로 자른다. 끝을 넘는 동작은 마지막 값으로 채운다."""
    s, a = normalize(state), normalize(action)
    t = np.arange(len(s))
    x = np.concatenate([s[np.maximum(0, t - o)] for o in offsets(fps)], axis=1)
    future = np.minimum(len(a) - 1, t[:, None] + np.arange(1, chunk + 1))
    y = a[future]
    return x, y.reshape(len(s), -1)


def main(folder: Path) -> None:
    cfg = json.loads((folder / "config.json").read_text())
    fps, steps, chunk = cfg["fps"], cfg["steps"], cfg["fps"]
    rng = np.random.default_rng(cfg["seed"])
    data = []
    for path in cfg["episodes"]:
        e = read_episode(Path(path))
        if e["joints"] != NAMES:
            raise ValueError(f"관절 구성이 다른 에피소드예요: {path}")
        data.append(samples(np.array(e["state"], np.float32), np.array(e["action"], np.float32), fps, chunk))
    # 세 개 이상이면 마지막 하나는 학습에 쓰지 않고, 처음 보는 데이터에서도 맞는지 확인하는 데 쓴다.
    held = data.pop() if len(data) >= 3 else None
    x, y = np.concatenate([d[0] for d in data]), np.concatenate([d[1] for d in data])

    net = Mlp.new(x.shape[1], y.shape[1], rng)
    m = {k: np.zeros_like(v) for k, v in net.p.items()}
    v = {k: np.zeros_like(w) for k, w in net.p.items()}
    every = max(1, steps // 100)
    running, started = [], time.monotonic()
    with (folder / "metrics.jsonl").open("a", buffering=1) as log:
        for step in range(1, steps + 1):
            i = rng.integers(0, len(x), cfg["batch_size"])
            # 상태에 잡음을 조금 섞으면 실행 중 시연에서 살짝 벗어나도 돌아오기 쉽다.
            noisy = x[i] + rng.normal(0, 0.003, (len(i), x.shape[1])).astype(np.float32)
            out, cache = net.forward(noisy)
            err = out - y[i]
            loss = float(np.mean(err**2))
            if not np.isfinite(loss):
                raise ValueError("손실이 발산했어요. 학습률을 낮춰 주세요.")
            running.append(loss)
            lr = cfg["learning_rate"] * 0.5 * (1 + math.cos(math.pi * step / steps))
            for k, g in net.gradients(cache, 2 * err / err.size).items():  # Adam
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                net.p[k] -= lr * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
            if step % every == 0 or step == steps:
                row = {"step": step, "loss": float(np.mean(running)), "elapsed": round(time.monotonic() - started, 2)}
                if held:
                    row["val_loss"] = float(np.mean((net.forward(held[0])[0] - held[1]) ** 2))
                log.write(json.dumps(row) + "\n")
                running = []
            if step % cfg["save_every"] == 0 or step == steps:
                save_checkpoint(folder / f"step_{step:06d}.npz", net, fps, chunk)


if __name__ == "__main__":
    os.nice(10)
    try:
        main(Path(sys.argv[1]))
    except (ValueError, OSError) as e:
        (Path(sys.argv[1]) / "error.txt").write_text(str(e))
        sys.exit(1)
