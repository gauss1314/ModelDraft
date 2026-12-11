"""下载 Yambda-50M（yandex/yambda，Apache 2.0），构造类离网标签，转成三张表并生成配置。

用法：python scripts/prepare_yambda.py [--raw-dir data/raw] [--out-dir data/yambda50m]
产物：<out-dir>/{daily,wide,labels}.parquet 和 configs/yambda50m.yaml。
标签定义和时间切分见 docs/03_公开数据集验证.md。
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from _common import ROOT  # noqa: F401  （把 src 加入路径）

from churnseq.data.public import daily_table, dense_from_long, group_pattern, hf_download, wide_and_labels
from churnseq.utils import log

REPO = "yandex/yambda"
FILE = "flat/50m/multi_event.parquet"
START = dt.date(2026, 1, 1)      # 原始时间戳是匿名化的相对时间，这里只是把第 0 天对齐到一个日期
METRICS = ["listen_cnt", "listen_min", "full_listen_cnt", "skip_cnt", "organic_listen_cnt",
           "distinct_tracks", "like_cnt", "dislike_cnt", "unlike_cnt", "undislike_cnt"]
SEQ_LEN, WINDOW, LOOKBACK, MIN_TENURE = 112, 30, 28, 30


def aggregate(path: Path) -> pd.DataFrame:
    """事件 -> 用户 × 天的指标。

    timestamp 的取值已经是秒（只是按 5 秒取整，取值都是 5 的倍数），不要再乘 5。
    数据集说明页写的是"binned into 5s units"，容易误读成"单位是 5 秒"；
    50M 版本的最大值约 2600 万，按秒算约 301 天，乘 5 会变成约 1505 天（4 年多），不合理。
    """
    cols = ["uid", "item_id", "timestamp", "is_organic", "event_type", "played_ratio_pct", "track_length_seconds"]
    t = pq.read_table(path, columns=cols).to_pandas()
    log(f"读取 {len(t):,} 条事件，用户 {t['uid'].nunique():,}")
    t["day"] = (t["timestamp"].astype(np.int64) // 86400).astype(np.int32)
    et = t["event_type"].astype(str)
    lis = et == "listen"
    ratio = t["played_ratio_pct"].astype("float32").fillna(0)
    length = t["track_length_seconds"].astype("float32").fillna(0)
    df = pd.DataFrame({
        "uid": t["uid"], "day": t["day"],
        "listen_cnt": lis.astype(np.int32),
        "listen_min": (ratio.clip(upper=100) / 100 * length / 60).where(lis, 0).astype("float32"),
        "full_listen_cnt": (lis & (ratio >= 50)).astype(np.int32),
        "skip_cnt": (lis & (ratio < 10)).astype(np.int32),
        "organic_listen_cnt": (lis & (t["is_organic"] == 1)).astype(np.int32),
        "like_cnt": (et == "like").astype(np.int32),
        "dislike_cnt": (et == "dislike").astype(np.int32),
        "unlike_cnt": (et == "unlike").astype(np.int32),
        "undislike_cnt": (et == "undislike").astype(np.int32),
    })
    agg = df.groupby(["uid", "day"], sort=False).sum().reset_index()
    tracks = t.loc[lis, ["uid", "day", "item_id"]].groupby(["uid", "day"])["item_id"].nunique()
    agg = agg.merge(tracks.rename("distinct_tracks").reset_index(), on=["uid", "day"], how="left")
    agg["distinct_tracks"] = agg["distinct_tracks"].fillna(0)
    return agg


def split_cutoffs(T: int):
    test = T - WINDOW
    val = test - WINDOW
    train = [c for c in (val - 2 * WINDOW, val - WINDOW) if c >= SEQ_LEN]
    return train, val, test


def write_config(out_dir: Path, T: int, train, val, test):
    base = yaml.safe_load(open(ROOT / "configs" / "synthetic_cpu.yaml", encoding="utf-8"))
    d = lambda i: str(START + dt.timedelta(days=int(i)))  # noqa: E731
    base["paths"] = {k: str(out_dir / f"{k}.parquet") for k in ["daily", "wide", "labels"]}
    base["paths"]["output_dir"] = "outputs/yambda50m"
    base["data"].update({"start_date": str(START), "num_days": int(T), "time_unit": "day", "metrics": METRICS,
                         "wide_categorical": [], "wide_group_patterns": [group_pattern(METRICS)]})
    base["time"].update({"seq_len": SEQ_LEN, "label_gap": 0, "label_window": WINDOW,
                         "train_cutoffs": [d(c) for c in train], "val_cutoff": d(val), "test_cutoff": d(test)})
    base["pretrain"]["forecast"].update({"zero_metrics": ["listen_cnt"], "positive_metrics": ["like_cnt"]})
    path = ROOT / "configs" / "yambda50m.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 由 scripts/prepare_yambda.py 生成：Yambda-50M，类离网标签 = 截止日后 30 天无任何行为。\n"
                "# 模型和训练参数沿用 synthetic_cpu.yaml（CPU 小模型）。\n")
        yaml.safe_dump(base, f, allow_unicode=True, sort_keys=False)
    log(f"配置 -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default="data/raw/yambda")
    p.add_argument("--out-dir", default="data/yambda50m")
    p.add_argument("--raw-file", default=None, help="已下载的 multi_event.parquet，给出则不下载")
    a = p.parse_args()
    raw = Path(a.raw_file) if a.raw_file else hf_download(REPO, FILE, Path(a.raw_dir))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    agg = aggregate(raw)
    users, X, obs = dense_from_long(agg, "uid", "day", METRICS)
    T = X.shape[1]
    log(f"用户 {len(users):,}，时间跨度 {T} 天，有行为的用户-天 {int(obs.sum()):,}")
    train, val, test = split_cutoffs(T)
    log(f"切点（第几天）：训练 {train}，验证 {val}，测试 {test}")
    to_date = lambda i: START + dt.timedelta(days=int(i))  # noqa: E731

    daily = daily_table(users, X, obs, METRICS, START)
    wide, labels = wide_and_labels(users, X, obs, METRICS, train + [val, test], block=7, n_blocks=16,
                                   label_window=WINDOW, active_lookback=LOOKBACK, min_tenure=MIN_TENURE,
                                   to_date=to_date)
    for name, df in [("daily", daily), ("wide", wide), ("labels", labels)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
        log(f"{name}: {df.shape} -> {out / name}.parquet")
    write_config(out, T, train, val, test)


if __name__ == "__main__":
    main()
