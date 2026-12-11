"""日级明细表 -> 稠密序列缓存（设计文档 3.3 节）。

产物（seq_cache 目录）：
- X.npy         memmap，形状 [N, T, F]，float16，log1p(指标值)
- observed.npy  [N, T]，bool，这一天有没有记录
- users.npy     [N]，排好序的用户 ID
- meta.json     指标列表、起始日、天数

日级表可以是多个分片文件，每个分片必须包含若干用户的完整记录。
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import log
from .timeline import Timeline


def read_table(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    path = str(path)
    if path.endswith(".csv") or path.endswith(".csv.gz"):
        return pd.read_csv(path, usecols=columns)
    return pd.read_parquet(path, columns=columns)


def list_files(pattern: str) -> list[str]:
    files = sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
    if not files or not Path(files[0]).exists():
        raise FileNotFoundError(f"找不到日级明细表：{pattern}")
    return files


def build_sequence_cache(cfg, cache_dir: str | Path, max_users: int | None = None, seed: int = 0) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tl = Timeline.from_config(cfg)
    ucol, dcol = cfg.data.columns.user_id, cfg.data.columns.date
    metrics = list(cfg.data.metrics)
    files = list_files(cfg.paths.daily)

    # 第一遍：收集用户
    log(f"读取用户列表：{len(files)} 个文件")
    users = np.unique(np.concatenate([np.asarray(read_table(f, [ucol])[ucol].unique()).astype(str) for f in files]))
    if max_users and len(users) > max_users:
        rng = np.random.default_rng(seed)
        users = np.sort(rng.choice(users, max_users, replace=False))
        log(f"抽样 {max_users} 个用户")
    N, T, F = len(users), tl.num_days, len(metrics)
    log(f"用户 {N}，天数 {T}，指标 {F}，缓存约 {N * T * F * 2 / 1e9:.2f} GB")

    X = np.lib.format.open_memmap(cache_dir / "X.npy", mode="w+", dtype=np.float16, shape=(N, T, F))
    obs = np.lib.format.open_memmap(cache_dir / "observed.npy", mode="w+", dtype=bool, shape=(N, T))

    # 第二遍：按分片写入
    n_rows = n_out = 0
    for f in files:
        df = read_table(f, [ucol, dcol] + metrics)
        uid = np.asarray(df[ucol]).astype(str)
        ui = np.searchsorted(users, uid)
        ui_ok = (ui < N) & (users[np.minimum(ui, N - 1)] == uid)
        di = tl.dates_to_idx(pd.to_datetime(df[dcol]).to_numpy())
        keep = ui_ok & (di >= 0) & (di < T)
        n_out += int((~((di >= 0) & (di < T))).sum())
        v = df[metrics].to_numpy(dtype=np.float32, na_value=0.0)
        v = np.log1p(np.clip(v, 0, None)).astype(np.float16)
        X[ui[keep], di[keep]] = v[keep]
        obs[ui[keep], di[keep]] = True
        n_rows += int(keep.sum())
    if n_out:
        log(f"有 {n_out} 行日期不在时间轴范围内，已忽略")
    X.flush()
    obs.flush()
    np.save(cache_dir / "users.npy", users)
    meta = {"metrics": metrics, "start_date": str(tl.start_date), "num_days": T, "n_users": int(N), "n_rows": n_rows}
    with open(cache_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    log(f"写入 {n_rows} 行 -> {cache_dir}")
    return cache_dir


class SeqStore:
    """只读访问序列缓存。"""

    def __init__(self, cache_dir: str | Path, cfg=None):
        cache_dir = Path(cache_dir)
        with open(cache_dir / "meta.json", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.X = np.load(cache_dir / "X.npy", mmap_mode="r")
        self.observed = np.load(cache_dir / "observed.npy")  # [N, T] bool，体积小，直接进内存
        self.users = np.load(cache_dir / "users.npy", allow_pickle=False)
        self.metrics = self.meta["metrics"]
        self.tl = Timeline(pd.Timestamp(self.meta["start_date"]).date(), self.meta["num_days"])
        # 前缀和，用于快速统计窗口内有记录的天数；int16 足够（天数 < 32768）
        self._obs_cum = np.concatenate([np.zeros((len(self.users), 1), np.int16),
                                        self.observed.cumsum(1, dtype=np.int16)], axis=1)
        if cfg is not None:
            if list(cfg.data.metrics) != self.metrics:
                raise ValueError("配置里的 data.metrics 与序列缓存不一致，请重新运行 build_sequences.py")
            if str(Timeline.from_config(cfg).start_date) != self.meta["start_date"]:
                raise ValueError("配置里的 data.start_date 与序列缓存不一致，请重新运行 build_sequences.py")

    @property
    def n_users(self) -> int:
        return len(self.users)

    def user_index(self, user_ids) -> np.ndarray:
        """用户 ID -> 下标，不在缓存里的返回 -1。"""
        uid = np.asarray(user_ids).astype(str)
        ui = np.searchsorted(self.users, uid)
        ui = np.minimum(ui, self.n_users - 1)
        return np.where(self.users[ui] == uid, ui, -1)

    def observed_count(self, uidx: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """[start, end) 内有记录的天数。"""
        return self._obs_cum[uidx, end] - self._obs_cum[uidx, start]

    def slice(self, uidx: np.ndarray, start: np.ndarray, length: int):
        """取 [start, start+length) 的数据，返回 (log1p 值 float32 [B, length, F], observed [B, length])。"""
        order = np.argsort(uidx, kind="stable")  # 按用户排序读 memmap，局部性更好
        u = uidx[order]
        days = start[order, None] + np.arange(length)[None, :]
        x = np.asarray(self.X[u[:, None], days], dtype=np.float32)
        o = self.observed[u[:, None], days]
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return x[inv], o[inv]
