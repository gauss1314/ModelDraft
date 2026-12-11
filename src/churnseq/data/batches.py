"""样本构造与 batch 组装（设计文档 3.2、6.1～6.3、7.1 节）。

所有样本都表示成 (用户下标 uidx, 截止日下标 cutoff)，输入窗口是 [cutoff-L, cutoff)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..utils import log
from .build_cache import SeqStore, read_table
from .preprocess import Preprocessor
from .timeline import TimeSplit, Timeline


# ---------------------------------------------------------------- 样本
def pretrain_samples(store: SeqStore, split: TimeSplit, min_observed_days: int,
                     max_users: int | None = None, seed: int = 0):
    """多切点滑窗：每个用户 × 每个预训练切点一个样本，过滤掉有记录天数太少的窗口。"""
    rng = np.random.default_rng(seed)
    users = np.arange(store.n_users)
    if max_users and store.n_users > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    cuts = np.asarray(split.pretrain_cutoffs)
    U = np.repeat(users, len(cuts))
    C = np.tile(cuts, len(users))
    cnt = store.observed_count(U, C - split.seq_len, C)
    keep = cnt >= min_observed_days
    log(f"预训练样本：{len(users)} 用户 × {len(cuts)} 切点 = {len(U)}，保留 {keep.sum()}")
    return U[keep], C[keep]


def label_samples(cfg, store: SeqStore, tl: Timeline, split: TimeSplit) -> pd.DataFrame:
    """读标签表，映射到缓存下标，并标注所属切分（train/val/test）。"""
    cols = cfg.data.columns
    df = read_table(cfg.paths.labels, [cols.user_id, cols.cutoff, cols.label])
    df = df.rename(columns={cols.user_id: "user_id", cols.cutoff: "cutoff_date", cols.label: "label"})
    df["user_id"] = np.asarray(df["user_id"]).astype(str)
    df["cutoff_date"] = pd.to_datetime(df["cutoff_date"])
    df["cutoff"] = tl.dates_to_idx(df["cutoff_date"].to_numpy())
    name = {c: "train" for c in split.train_cutoffs}
    name[split.val_cutoff] = "val"
    name[split.test_cutoff] = "test"
    df["split"] = df["cutoff"].map(name)
    n0 = len(df)
    df = df[df["split"].notna()].copy()
    n1 = len(df)
    df["uidx"] = store.user_index(df["user_id"].to_numpy())
    miss = int((df["uidx"] < 0).sum())
    df = df[df["uidx"] >= 0].reset_index(drop=True)
    # 所有实验（GBDT、端到端、纯序列）都在同一批样本上比较：要求宽表里也有这一行
    n2 = len(df)
    if cfg.paths.get("wide"):
        w = read_table(cfg.paths.wide, [cols.user_id, cols.cutoff])
        wk = pd.DataFrame({"user_id": np.asarray(w[cols.user_id]).astype(str),
                           "cutoff": tl.dates_to_idx(pd.to_datetime(w[cols.cutoff]).to_numpy())})
        df = df.merge(wk.drop_duplicates(), on=["user_id", "cutoff"], how="inner")
    log(f"标签样本 {n0} 行：不属于任何切点 {n0 - n1} 行，序列缓存里找不到用户 {miss} 行，"
        f"宽表里找不到 {n2 - len(df)} 行，保留 {len(df)} 行")
    for s in ["train", "val", "test"]:
        part = df[df["split"] == s]
        log(f"  {s}: {len(part)} 行，离网率 {part['label'].mean():.4f}")
    return df


def iter_batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator | None = None):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, batch_size):
        yield idx[s:s + batch_size]


# ---------------------------------------------------------------- batch
class BatchBuilder:
    """把 (uidx, cutoff) 变成模型输入。"""

    def __init__(self, store: SeqStore, prep: Preprocessor, seq_len: int, device):
        self.store, self.prep, self.L, self.device = store, prep, seq_len, device
        self.mean, self.std, self.edges = prep.tensors(device)

    def inputs(self, uidx: np.ndarray, cutoff: np.ndarray) -> dict:
        L = self.L
        x_log, obs = self.store.slice(uidx, cutoff - L, L)
        dow = self.store.tl.dow(cutoff[:, None] - L + np.arange(L)[None, :])
        dev = self.device
        x_log = torch.from_numpy(x_log).to(dev)
        obs = torch.from_numpy(obs).to(dev)
        o = obs.unsqueeze(-1).float()
        return {
            "x": (x_log - self.mean) / self.std * o,        # 标准化，缺失天置 0（模型里会换成 [MISSING]）
            "zero": (x_log == 0).float() * o,               # "是否为 0" 标志位
            "obs": obs,
            "dow": torch.from_numpy(dow).long().to(dev),
            "x_log": x_log,
        }

    def span_mask(self, obs: torch.Tensor, ratio: float, smin: int, smax: int, rng: np.random.Generator):
        """连续片段掩码：随机若干段 [smin, smax] 天，总量约 ratio。"""
        B, L = obs.shape
        n_spans = max(1, int(np.ceil(ratio * L / ((smin + smax) / 2))))
        starts = rng.integers(0, L, (B, n_spans))
        lens = rng.integers(smin, smax + 1, (B, n_spans))
        pos = np.arange(L)[None, None, :]
        m = ((pos >= starts[..., None]) & (pos < (starts + lens)[..., None])).any(1)
        return torch.from_numpy(m).to(obs.device)

    def forecast_targets(self, uidx, cutoff, horizon: int, zero_idx: list[int], pos_idx: list[int]) -> dict:
        """未来 H 天汇总：各指标总量 log1p + 活跃天占比（回归），指定指标是否归零/为正（二分类）。"""
        x_log, obs = self.store.slice(uidx, cutoff, horizon)
        raw = np.expm1(x_log) * obs[..., None]
        sums = raw.sum(1)                                       # [B, F]
        active = ((raw.sum(2) > 0) & obs).mean(1, keepdims=True)  # [B, 1]
        reg = np.concatenate([np.log1p(sums), active], 1)
        bins = np.concatenate([(sums[:, zero_idx] == 0), (sums[:, pos_idx] > 0)], 1).astype(np.float32)
        dev = self.device
        return {"reg": torch.from_numpy(reg.astype(np.float32)).to(dev),
                "bin": torch.from_numpy(bins).to(dev)}
