"""通用小工具：日志、随机种子、设备选择、JSON 读写。"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(cfg) -> torch.device:
    want = cfg.train.get("device", "auto")
    if want == "auto":
        want = "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cpu" and cfg.train.get("num_threads"):
        torch.set_num_threads(int(cfg.train.num_threads))
    return torch.device(want)


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
