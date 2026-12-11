"""预处理统计量（设计文档 3.2、6.2 节）：标准化的均值方差、掩码重建的分桶边界。

只用 pretrain_end 之前、抽样用户的数据计算，保存为 JSON，预训练和微调共用。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..utils import load_json, save_json
from .build_cache import SeqStore


@dataclass
class Preprocessor:
    metrics: list[str]
    mean: list[float]       # 每个指标 log1p 值的均值（只算有记录的天）
    std: list[float]
    bin_edges: list[list[float]]  # 每个指标正值部分的分位数边界，长度 n_bins-2
    n_bins: int

    @classmethod
    def fit(cls, store: SeqStore, end: int, n_bins: int, max_users: int = 20000, seed: int = 0) -> "Preprocessor":
        rng = np.random.default_rng(seed)
        n = min(max_users, store.n_users)
        uidx = np.sort(rng.choice(store.n_users, n, replace=False))
        x = np.asarray(store.X[uidx, :end], dtype=np.float32)  # [n, end, F]
        o = store.observed[uidx, :end]
        v = x[o]  # [M, F]
        mean = v.mean(0)
        std = v.std(0) + 1e-6
        qs = np.linspace(0, 1, n_bins)[1:-1]  # 正值切成 n_bins-1 个桶，需要 n_bins-2 个边界
        edges = []
        for f in range(v.shape[1]):
            pos = v[:, f][v[:, f] > 0]
            edges.append(np.quantile(pos, qs).tolist() if len(pos) else [0.0] * len(qs))
        return cls(list(store.metrics), mean.tolist(), std.tolist(), edges, n_bins)

    def save(self, path) -> None:
        save_json(asdict(self), path)

    @classmethod
    def load(cls, path) -> "Preprocessor":
        return cls(**load_json(path))

    # ---- torch 端变换 ----
    def tensors(self, device):
        mean = torch.tensor(self.mean, dtype=torch.float32, device=device)
        std = torch.tensor(self.std, dtype=torch.float32, device=device)
        edges = torch.tensor(self.bin_edges, dtype=torch.float32, device=device)  # [F, K-2]
        return mean, std, edges

    @staticmethod
    def to_bins(x_log: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """log1p 值 [B, L, F] -> 桶编号 [B, L, F]：0 = 值为 0，1..K-1 = 正值分位数桶。"""
        out = torch.zeros_like(x_log, dtype=torch.long)
        for f in range(x_log.shape[-1]):
            b = torch.bucketize(x_log[..., f].contiguous(), edges[f].contiguous(), right=True) + 1
            out[..., f] = torch.where(x_log[..., f] > 0, b, torch.zeros_like(b))
        return out
