"""下载 Yambda-50M 或 Yambda-500M（yandex/yambda，Apache 2.0），构造类离网标签，转成三张表并生成配置。

用法：python scripts/prepare_yambda.py [--size 50m|500m] [--raw-dir data/raw/yambda] [--out-dir data/yambda<size>]
产物：<out-dir>/{daily,wide,labels}.parquet 和 configs/yambda<size>.yaml。
500M 版本有 4.8 亿条事件，按行组分批读取（文件按 uid 排序），内存约 15 GB 的机器也能转。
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
FILES = {"50m": "flat/50m/multi_event.parquet", "500m": "flat/500m/multi_event.parquet"}
START = dt.date(2026, 1, 1)      # 原始时间戳是匿名化的相对时间，这里只是把第 0 天对齐到一个日期
METRICS = ["listen_cnt", "listen_min", "full_listen_cnt", "skip_cnt", "organic_listen_cnt",
           "distinct_tracks", "like_cnt", "dislike_cnt", "unlike_cnt", "undislike_cnt"]
SEQ_LEN, WINDOW, LOOKBACK, MIN_TENURE = 112, 30, 28, 30


def aggregate(path: Path, row_groups_per_batch: int = 40) -> pd.DataFrame:
    """事件 -> 用户 × 天的指标。按行组分批读取，每批末尾那个用户的事件留到下一批，保证每个用户整段聚合
    （文件按 uid 排序；若不是，退回整表读取）。

    timestamp 的取值已经是秒（只是按 5 秒取整，取值都是 5 的倍数），不要再乘 5。
    数据集说明页写的是"binned into 5s units"，容易误读成"单位是 5 秒"；
    50M 版本的最大值约 2600 万，按秒算约 301 天，乘 5 会变成约 1505 天（4 年多），不合理。
    """
    cols = ["uid", "item_id", "timestamp", "is_organic", "event_type", "played_ratio_pct", "track_length_seconds"]
    f = pq.ParquetFile(path)
    n_rg = f.metadata.num_row_groups
    uid_col = f.schema_arrow.get_field_index("uid")
    stats = [f.metadata.row_group(i).column(uid_col).statistics for i in range(n_rg)]
    is_sorted = all(s is not None for s in stats) and all(stats[i].max <= stats[i + 1].min for i in range(n_rg - 1))
    if not is_sorted:
        log("文件没有按 uid 排序，整表读取")
        t = pq.read_table(path, columns=cols).to_pandas()
        log(f"读取 {len(t):,} 条事件，用户 {t['uid'].nunique():,}")
        return _aggregate_frame(t)
    parts, carry, n_events = [], None, 0
    for start in range(0, n_rg, row_groups_per_batch):
        rgs = list(range(start, min(start + row_groups_per_batch, n_rg)))
        t = f.read_row_groups(rgs, columns=cols).to_pandas()
        n_events += len(t)
        if carry is not None:
            t = pd.concat([carry, t], ignore_index=True)
        if rgs[-1] < n_rg - 1:
            last_uid = t["uid"].iloc[-1]
            carry, t = t[t["uid"] == last_uid], t[t["uid"] != last_uid]
        else:
            carry = None
        parts.append(_aggregate_frame(t))
        log(f"  行组 {rgs[-1] + 1}/{n_rg}：累计 {n_events:,} 条事件")
    agg = pd.concat(parts, ignore_index=True)
    log(f"读取 {n_events:,} 条事件，用户 {agg['uid'].nunique():,}")
    return agg


def _aggregate_frame(t: pd.DataFrame) -> pd.DataFrame:
    """一批完整用户的事件 -> 用户 × 天的指标。"""
    t = t.copy()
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


def split_cutoffs(T: int, n_train: int):
    """测试切点 = T - 30，验证切点再往前 30 天；训练切点从验证切点往前每 30 天一个，最多 n_train 个。
    相邻训练切点的标签窗口不重叠，最后一个训练切点的标签窗口在验证切点前结束。"""
    test = T - WINDOW
    val = test - WINDOW
    hist = max(SEQ_LEN, 7 * 16)   # 序列和宽表（16 周）都要有完整历史
    train = [val - k * WINDOW for k in range(n_train, 0, -1) if val - k * WINDOW >= hist]
    return train, val, test


def write_config(out_dir: Path, T: int, train, val, test, size: str):
    base = yaml.safe_load(open(ROOT / "configs" / "synthetic_cpu.yaml", encoding="utf-8"))
    d = lambda i: str(START + dt.timedelta(days=int(i)))  # noqa: E731
    base["paths"] = {k: str(out_dir / f"{k}.parquet") for k in ["daily", "wide", "labels"]}
    base["paths"]["output_dir"] = f"outputs/yambda{size}"
    base["data"].update({"start_date": str(START), "num_days": int(T), "time_unit": "day", "metrics": METRICS,
                         "wide_categorical": [], "wide_group_patterns": [group_pattern(METRICS)]})
    base["time"].update({"seq_len": SEQ_LEN, "label_gap": 0, "label_window": WINDOW,
                         "train_cutoffs": [d(c) for c in train], "val_cutoff": d(val), "test_cutoff": d(test)})
    base["pretrain"]["forecast"].update({"zero_metrics": ["listen_cnt"], "positive_metrics": ["like_cnt"]})
    path = ROOT / "configs" / f"yambda{size}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# 由 scripts/prepare_yambda.py 生成：Yambda-{size.upper()}，类离网标签 = 截止日后 30 天无任何行为。\n"
                "# 模型和训练参数沿用 synthetic_cpu.yaml（CPU 小模型）。\n")
        yaml.safe_dump(base, f, allow_unicode=True, sort_keys=False)
    log(f"配置 -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=sorted(FILES), default="50m", help="50m：1 万用户；500m：10 万用户")
    p.add_argument("--raw-dir", default="data/raw/yambda")
    p.add_argument("--out-dir", default=None, help="默认 data/yambda<size>")
    p.add_argument("--raw-file", default=None, help="已下载的 multi_event.parquet，给出则不下载")
    p.add_argument("--n-train-cutoffs", type=int, default=12,
                   help="训练切点个数上限（每 30 天一个，历史不足 112 天的自动去掉）。两个版本都约 301 天，截断标签窗口后 50M 实际得到 3 个")
    p.add_argument("--no-trim-end", action="store_true",
                   help="不按用户最后一次行为的最早一天截断标签窗口（会让最后一个切点的类离网率变成 0）")
    a = p.parse_args()
    raw = Path(a.raw_file) if a.raw_file else hf_download(REPO, FILES[a.size], Path(a.raw_dir))
    out = Path(a.out_dir or f"data/yambda{a.size}")
    out.mkdir(parents=True, exist_ok=True)

    agg = aggregate(raw)
    users, X, obs = dense_from_long(agg, "uid", "day", METRICS)
    T = X.shape[1]
    log(f"用户 {len(users):,}，时间跨度 {T} 天，有行为的用户-天 {int(obs.sum()):,}")
    # Yambda 的用户是按"数据末尾仍活跃"选出来的：每个用户的最后一次行为都不早于第 286 天（共 301 天）。
    # 标签窗口如果盖到这段时间，所有人都"会回来"，类离网率为 0。所以标签窗口只能用到
    # "所有用户最后一次行为的最早一天"之前，切点从这一天往前推，而不是从数据末尾往前推。
    last = np.where(obs.any(1), T - 1 - np.argmax(obs[:, ::-1], 1), -1)
    label_end = T if a.no_trim_end else int(last.min())
    if label_end < T:
        log(f"所有用户最后一次行为都不早于第 {label_end} 天（数据共 {T} 天）："
            f"标签窗口截止到第 {label_end} 天，之后的 {T - label_end} 天不进任何标签窗口")
    train, val, test = split_cutoffs(label_end, a.n_train_cutoffs)
    log(f"切点（第几天）：训练 {train}，验证 {val}，测试 {test}")
    to_date = lambda i: START + dt.timedelta(days=int(i))  # noqa: E731

    daily = daily_table(users, X, obs, METRICS, START)
    wide, labels = wide_and_labels(users, X, obs, METRICS, train + [val, test], block=7, n_blocks=16,
                                   label_window=WINDOW, active_lookback=LOOKBACK, min_tenure=MIN_TENURE,
                                   to_date=to_date)
    for name, df in [("daily", daily), ("wide", wide), ("labels", labels)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
        log(f"{name}: {df.shape} -> {out / name}.parquet")
    write_config(out, T, train, val, test, a.size)


if __name__ == "__main__":
    main()
