"""宽表字段的读取与预处理（设计文档 5.2 节）：每个字段变成一个 token。

- 数值字段：按训练集分位数做分段线性编码（piecewise linear encoding, PLE），空值单独标记；
- 类别字段：按训练集取值建词表，没见过的值和空值归到 0 号。

预处理统计量只用"截止日早于 pretrain_end 的快照"拟合（训练切点的快照都满足），保存成 JSON，
预训练和微调共用。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from ..utils import load_json, log, save_json
from .build_cache import read_table
from .timeline import Timeline

KEYS = ["user_id", "cutoff"]


def load_wide_table(cfg, tl: Timeline) -> pd.DataFrame:
    """读宽表，统一成 user_id（字符串）+ cutoff（时间轴下标）+ 特征列。"""
    cols = cfg.data.columns
    w = read_table(cfg.paths.wide)
    w = w.rename(columns={cols.user_id: "user_id", cols.cutoff: "cutoff_date"})
    w["user_id"] = np.asarray(w["user_id"]).astype(str)
    w["cutoff"] = tl.dates_to_idx(pd.to_datetime(w["cutoff_date"]).to_numpy())
    drop = ["cutoff_date"] + [c for c in [cols.label] if c in w.columns]
    w = w.drop(columns=drop)
    dup = int(w.duplicated(KEYS).sum())
    if dup:
        raise ValueError(f"宽表里有 {dup} 行（用户, 截止日）重复")
    return w


def feature_columns(cfg, wide: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [c for c in (cfg.data.get("wide_categorical") or []) if c in wide.columns]
    num = [c for c in wide.columns if c not in KEYS and c not in cat]
    return num, cat


def group_fields(cols: list[str], patterns) -> tuple[list[int], list[str]]:
    """把字段分组，每组一个 token。patterns 是正则列表，第一个捕获组相同的字段归为一组，
    例如 "^(.+?)_(w\\d{2}|mean16w)$" 会把 data_mb_w01..w16、data_mb_mean16w 合成一个 "data_mb" token。
    不匹配任何正则的字段自成一组。"""
    regs = [re.compile(p) for p in (patterns or [])]
    names, gids = [], []
    for c in cols:
        key = c
        for r in regs:
            m = r.match(c)
            if m:
                key = "组:" + (m.group(1) if m.groups() else m.group(0))
                break
        if key not in names:
            names.append(key)
        gids.append(names.index(key))
    return gids, names


@dataclass
class WidePreprocessor:
    num_cols: list[str]
    cat_cols: list[str]
    edges: list[list[float]]          # 每个数值字段 n_bins+1 个分位数边界
    cat_vocab: dict[str, list[str]]   # 每个类别字段的取值表，下标 +1 就是编号
    n_bins: int
    group_ids: list[int]              # 每个字段（先数值后类别）属于哪个 token
    group_names: list[str]

    @classmethod
    def fit(cls, df: pd.DataFrame, num_cols, cat_cols, n_bins: int, group_patterns=(),
            min_count: int = 20) -> "WidePreprocessor":
        qs = np.linspace(0, 1, n_bins + 1)
        edges = []
        for c in num_cols:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
            v = v[np.isfinite(v)]
            edges.append(np.quantile(v, qs).tolist() if len(v) else [0.0] * (n_bins + 1))
        vocab = {}
        for c in cat_cols:
            vc = df[c].astype(str).value_counts()
            vocab[c] = vc[vc >= min_count].index.tolist()
        gids, names = group_fields(list(num_cols) + list(cat_cols), group_patterns)
        log(f"宽表预处理：数值字段 {len(num_cols)} 个，类别字段 {len(cat_cols)} 个，"
            f"合成 {len(names)} 个 token，拟合样本 {len(df)} 行")
        return cls(list(num_cols), list(cat_cols), edges, vocab, n_bins, gids, names)

    def save(self, path) -> None:
        save_json(asdict(self), path)

    @classmethod
    def load(cls, path) -> "WidePreprocessor":
        return cls(**load_json(path))

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """返回 (数值 float32 [n, n_num]，空值保留 NaN；类别 int64 [n, n_cat]，0 = 未知或空)。"""
        num = np.stack([pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32) for c in self.num_cols], 1) \
            if self.num_cols else np.zeros((len(df), 0), np.float32)
        cats = []
        for c in self.cat_cols:
            m = {v: i + 1 for i, v in enumerate(self.cat_vocab[c])}
            cats.append(df[c].astype(str).map(m).fillna(0).to_numpy(np.int64))
        cat = np.stack(cats, 1) if cats else np.zeros((len(df), 0), np.int64)
        return num, cat

    def spec(self) -> dict:
        """模型需要的结构信息。"""
        return {"n_num": len(self.num_cols), "n_bins": self.n_bins, "edges": self.edges,
                "cat_cards": [len(self.cat_vocab[c]) + 1 for c in self.cat_cols],
                "group_ids": self.group_ids, "n_groups": len(self.group_names)}


def attach_wide(samples: pd.DataFrame, wide: pd.DataFrame, wp: WidePreprocessor):
    """按（用户, 截止日）把宽表特征对齐到样本上。样本必须都能在宽表里找到。"""
    m = samples[KEYS].merge(wide, on=KEYS, how="left", indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError(f"{int((m['_merge'] != 'both').sum())} 个样本在宽表里找不到")
    return wp.transform(m)


def wide_tensors(num: np.ndarray, cat: np.ndarray, device) -> dict:
    return {"wide_num": torch.from_numpy(np.ascontiguousarray(num)).to(device),
            "wide_cat": torch.from_numpy(np.ascontiguousarray(cat)).to(device)}


def fit_or_load_wide_preprocessor(cfg, wide: pd.DataFrame, fit_rows: pd.DataFrame, path, refit=False):
    """fit_rows：用于拟合的（用户, 截止日）样本，必须都早于 pretrain_end。"""
    from pathlib import Path
    if Path(path).exists() and not refit:
        return WidePreprocessor.load(path)
    num_cols, cat_cols = feature_columns(cfg, wide)
    df = fit_rows[KEYS].merge(wide, on=KEYS, how="inner")
    wp = WidePreprocessor.fit(df, num_cols, cat_cols, int(cfg.model.get("wide_bins", 16)),
                              cfg.data.get("wide_group_patterns") or [])
    wp.save(path)
    return wp
