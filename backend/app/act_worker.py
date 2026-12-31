"""ACT 추론 프로세스. `python -m app.act_worker <체크포인트 폴더> <통신용 fd>`

GPU와 메모리를 많이 쓰는 PyTorch를 제어 루프와 다른 프로세스에 둔다. 추론이 느려지거나
죽어도 로봇을 붙들고 있는 쪽은 그대로 돈다. (상태, 화면들)을 받아 앞으로의 동작 묶음을 돌려준다.
"""

import os
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path


def load(path: Path):
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.utils import prepare_observation_for_inference

    from .lerobot_io import decode
    from .storage import IMAGE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PreTrainedConfig.from_pretrained(path)
    config.device = device.type
    config.pretrained_backbone_weights = None  # 곧 학습한 값으로 덮으므로 기본 가중치를 내려받지 않는다
    policy = ACTPolicy.from_pretrained(path, config=config).to(device).eval()
    before, after = make_pre_post_processors(
        config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": device.type}})

    def predict(state: list[float], shots: dict[str, bytes]) -> np.ndarray:
        obs = {"observation.state": np.array(state, np.float32), **{IMAGE + n: decode(j) for n, j in shots.items()}}
        with torch.inference_mode():
            batch = before(prepare_observation_for_inference(obs, device))
            return after(policy.predict_action_chunk(batch))[0].float().cpu().numpy()

    names = [k.removeprefix(IMAGE) for k in config.image_features]
    shape = next(iter(config.image_features.values())).shape  # (채널, 세로, 가로)
    return predict, names, shape, device.type


def main() -> None:
    path, pipe = Path(sys.argv[1]), Connection(int(sys.argv[2]))
    try:
        import cv2
        import numpy as np

        predict, names, (_, h, w), device = load(path)
        blank = cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))[1].tobytes()
        for _ in range(3):  # 첫 추론은 준비 때문에 느리다. 로봇이 기다리지 않게 미리 돌린다.
            start = time.perf_counter()
            predict([0.0] * 6, dict.fromkeys(names, blank))
        pipe.send({"ready": True, "cameras": names, "device": device, "ms": (time.perf_counter() - start) * 1000})
    except Exception as e:
        pipe.send({"error": str(e) or type(e).__name__})
        raise
    while True:
        try:
            state, shots = pipe.recv()
        except EOFError:
            return
        try:
            start = time.perf_counter()
            pipe.send({"actions": predict(state, shots), "ms": (time.perf_counter() - start) * 1000})
        except Exception as e:
            pipe.send({"error": str(e) or type(e).__name__})


if __name__ == "__main__":
    os.nice(5)  # 제어 루프가 먼저다
    main()
