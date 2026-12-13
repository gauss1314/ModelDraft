"""公开推荐数据集（Yambda、VK-LSVD）转成三张表的公共部分。

公开数据集没有离网标签，这里按"不活跃"构造类离网标签，定义见 docs/03_公开数据集验证.md：

- 样本：截止日 c 之前 `active_lookback` 个时间步内至少有一次行为（相当于"在网"），
  且第一次行为不晚于 c - min_tenure（避免把刚出现的用户当成老用户）；
- 标签：c 起 `label_window` 个时间步内没有任何行为记为 1（"离网"），否则为 0。

宽表由同一份稠密数组聚合而来，粒度比序列粗（Yambda：按周，序列按天；VK-LSVD：按 4 周，序列按周），
用来模拟"宽表是人工汇总特征、序列是细粒度原始数据"的关系。
"""

from __future__ import annotations

import datetime as dt
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import log

HF_BASE = "https://huggingface.co/datasets"


def hf_download(repo: str, path: str, out_dir: Path) -> Path:
    """从 Hugging Face 下载数据集文件（公开数据集，不需要登录）；已存在则跳过。"""
    dst = out_dir / path
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE}/{repo}/resolve/main/{path}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    log(f"下载 {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    tmp.rename(dst)
    log(f"  -> {dst}（{dst.stat().st_size / 2**20:.1f} MB）")
    return dst


def dense_from_long(df: pd.DataFrame, user_col: str, step_col: str, metrics: list[str]):
    """长表（每行一个用户的一个时间步，已聚合）-> users, X[N, T, F] float32, observed[N, T] bool。"""
    users, uidx = np.unique(df[user_col].to_numpy(), return_inverse=True)
    T = int(df[step_col].max()) + 1
    X = np.zeros((len(users), T, len(metrics)), dtype=np.float32)
    obs = np.zeros((len(users), T), dtype=bool)
    t = df[step_col].to_numpy()
    X[uidx, t] = df[metrics].to_numpy(dtype=np.float32)
    obs[uidx, t] = True
    return users, X, obs


def daily_table(users, X, obs, metrics, start_date: dt.date, user_col="user_id", date_col="stat_date",
                step_days: int = 1) -> pd.DataFrame:
    """稠密数组 -> 日级明细表格式（只写有观测的行）。step_days=7 表示一个时间步是一周。"""
    uu, tt = np.nonzero(obs)
    dates = np.datetime64(start_date, "D") + (tt * step_days).astype("timedelta64[D]")
    out = pd.DataFrame({user_col: users[uu].astype(str), date_col: dates})
    for m, name in enumerate(metrics):
        out[name] = X[uu, tt, m]
    return out


def wide_and_labels(users, X, obs, metrics, cutoffs: list[int], *, block: int, n_blocks: int,
                    label_window: int, active_lookback: int, min_tenure: int, to_date,
                    label_gap: int = 0, static: pd.DataFrame | None = None, user_col="user_id", cutoff_col="cutoff_date",
                    label_col="churn"):
    """按截止日生成宽表快照和类离网标签。

    宽表字段（每个指标）：<指标>_b01..b{n_blocks}（最近一个块为 b01，每块 block 个时间步求和），
    <指标>_mean（各块均值），<指标>_ratio_recent（最近一块 / 其余块均值）。
    另有 active_steps（最近一块里有行为的时间步数）、steps_since_last、tenure_steps，以及 static 里的用户属性。
    注意 steps_since_last 实际是"最后一次行为在宽表窗口里的位置"（0 = 窗口第一步，block*n_blocks-1 = 截止前一步），
    越大越近；离截止日的天数 = block*n_blocks - 1 - steps_since_last。
    label_gap > 0 时标签看截止日后第 label_gap 步起的 label_window 步（提前更久预测）。
    """
    first = np.where(obs.any(1), obs.argmax(1), 10**9)
    has_event = obs & (X.sum(2) > 0) if X.size else obs
    hist_len = block * n_blocks
    wides, labs = [], []
    for c in cutoffs:
        recent = has_event[:, max(c - active_lookback, 0):c].any(1)
        elig = recent & (first <= c - min_tenure)
        idx = np.nonzero(elig)[0]
        if c - hist_len < 0:
            raise ValueError(f"截止步 {c} 之前不足 {hist_len} 步，无法生成宽表")
        hist = X[idx, c - hist_len:c]                                   # [n, hist_len, F]
        blocks = hist.reshape(len(idx), n_blocks, block, len(metrics)).sum(2)[:, ::-1]  # b01 = 最近
        cols = {}
        for m, name in enumerate(metrics):
            for k in range(n_blocks):
                cols[f"{name}_b{k + 1:02d}"] = blocks[:, k, m]
            cols[f"{name}_mean"] = blocks[:, :, m].mean(1)
            cols[f"{name}_ratio_recent"] = blocks[:, 0, m] / (blocks[:, 1:, m].mean(1) + 1e-3)
        ev = has_event[idx, c - hist_len:c]
        cols["active_steps"] = ev[:, -block:].sum(1)
        last = np.where(ev.any(1), hist_len - 1 - np.argmax(ev[:, ::-1], 1), hist_len)
        cols["steps_since_last"] = last
        cols["tenure_steps"] = c - first[idx]
        w = pd.DataFrame({user_col: users[idx].astype(str), cutoff_col: pd.Timestamp(to_date(c))})
        w = pd.concat([w, pd.DataFrame(cols)], axis=1)
        if static is not None:
            w = w.merge(static, on=user_col, how="left")
        wides.append(w)
        # 标签窗口 = [c + label_gap, c + label_gap + label_window)；间隔期内的行为不影响标签
        future = has_event[idx, c + label_gap:c + label_gap + label_window].any(1)
        labs.append(pd.DataFrame({user_col: users[idx].astype(str), cutoff_col: pd.Timestamp(to_date(c)),
                                  label_col: (~future).astype(int)}))
        log(f"  截止步 {c}（{to_date(c)}）：样本 {len(idx)}，类离网率 {(~future).mean():.4f}")
    return pd.concat(wides, ignore_index=True), pd.concat(labs, ignore_index=True)


def group_pattern(metrics: list[str]) -> str:
    """宽表字段分组正则：同一指标的各块和汇总字段合成一个 token。"""
    return "^(" + "|".join(metrics) + r")_(b\d{2}|mean|ratio_recent)$"
