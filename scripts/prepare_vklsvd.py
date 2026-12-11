"""下载 VK-LSVD 的 1% 随机用户子集（deepvk/VK-LSVD，subsamples/ur0.01，Apache 2.0），
构造类离网标签，转成三张表并生成配置。

VK-LSVD 只按周分文件、没有逐条时间戳，所以这里的"日级序列"实际是周级序列：一个时间步 = 一周，
配置里 data.time_unit = week（关闭星期几嵌入）。宽表按 4 周聚合，比序列粗一级。

用法：python scripts/prepare_vklsvd.py [--raw-dir data/raw/vklsvd] [--out-dir data/vklsvd_ur001]
标签定义和时间切分见 docs/03_公开数据集验证.md。
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from _common import ROOT  # noqa: F401

from churnseq.data.public import daily_table, dense_from_long, group_pattern, hf_download, wide_and_labels
from churnseq.utils import log

REPO = "deepvk/VK-LSVD"
SUB = "subsamples/ur0.01"
WEEKS = [(f"{SUB}/train/week_{i:02d}.parquet", i) for i in range(25)] + [(f"{SUB}/validation/week_25.parquet", 25)]
START = dt.date(2026, 1, 5)       # 原始数据没有日期，第 0 周对齐到一个周一
METRICS = ["views", "watch_min", "long_views", "likes", "dislikes", "shares", "bookmarks",
           "author_clicks", "comment_opens"]
SEQ_LEN, WINDOW, LOOKBACK, MIN_TENURE = 12, 4, 4, 4   # 单位：周


def aggregate_week(path: Path, week: int) -> pd.DataFrame:
    cols = ["user_id", "timespent", "like", "dislike", "share", "bookmark", "click_on_author", "open_comments"]
    t = pq.read_table(path, columns=cols).to_pandas()
    ts = t["timespent"].astype(np.float32)
    df = pd.DataFrame({
        "user_id": t["user_id"], "views": 1, "watch_min": ts / 60, "long_views": (ts >= 10).astype(np.int32),
        "likes": t["like"].astype(np.int32), "dislikes": t["dislike"].astype(np.int32),
        "shares": t["share"].astype(np.int32), "bookmarks": t["bookmark"].astype(np.int32),
        "author_clicks": t["click_on_author"].astype(np.int32), "comment_opens": t["open_comments"].astype(np.int32),
    })
    agg = df.groupby("user_id", sort=False).sum().reset_index()
    agg["week"] = week
    log(f"  第 {week} 周：{len(t):,} 条曝光，{len(agg):,} 个用户")
    return agg


def write_config(out_dir: Path, T: int, train, val, test):
    base = yaml.safe_load(open(ROOT / "configs" / "synthetic_cpu.yaml", encoding="utf-8"))
    d = lambda i: str(START + dt.timedelta(days=int(i)))  # noqa: E731  一个时间步在时间轴上占一天
    base["paths"] = {k: str(out_dir / f"{k}.parquet") for k in ["daily", "wide", "labels"]}
    base["paths"]["output_dir"] = "outputs/vklsvd_ur001"
    base["data"].update({"start_date": str(START), "num_days": int(T), "time_unit": "week", "metrics": METRICS,
                         "wide_categorical": ["gender", "geo"], "wide_group_patterns": [group_pattern(METRICS)]})
    base["time"].update({"seq_len": SEQ_LEN, "label_gap": 0, "label_window": WINDOW,
                         "train_cutoffs": [d(c) for c in train], "val_cutoff": d(val), "test_cutoff": d(test)})
    pt = base["pretrain"]
    pt.update({"cutoff_stride": 1, "min_observed_days": 3})
    pt["mask"].update({"span_min": 1, "span_max": 3})
    pt["forecast"].update({"horizon": WINDOW, "zero_metrics": ["views"], "positive_metrics": ["likes"]})
    path = ROOT / "configs" / "vklsvd_ur001.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 由 scripts/prepare_vklsvd.py 生成：VK-LSVD 1% 随机用户，时间步 = 周（时间轴上每步记为一天）。\n"
                "# 类离网标签 = 截止周后 4 周无任何曝光。模型和训练参数沿用 synthetic_cpu.yaml。\n")
        yaml.safe_dump(base, f, allow_unicode=True, sort_keys=False)
    log(f"配置 -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default="data/raw/vklsvd")
    p.add_argument("--out-dir", default="data/vklsvd_ur001")
    a = p.parse_args()
    raw, out = Path(a.raw_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    parts = [aggregate_week(hf_download(REPO, f, raw), w) for f, w in WEEKS]
    agg = pd.concat(parts, ignore_index=True)
    users, X, obs = dense_from_long(agg, "user_id", "week", METRICS)
    T = X.shape[1]
    log(f"用户 {len(users):,}，{T} 周")

    meta = pq.read_table(hf_download(REPO, "metadata/users_metadata.parquet", raw),
                         columns=["user_id", "age", "gender", "geo"]).to_pandas()
    meta = meta[meta["user_id"].isin(users)]
    meta["user_id"] = meta["user_id"].astype(str)
    meta["gender"] = meta["gender"].astype(str)
    meta["geo"] = meta["geo"].astype(str)

    test = T - WINDOW
    val = test - WINDOW
    train = [c for c in range(val - WINDOW - 2, val - WINDOW + 1) if c >= SEQ_LEN]
    log(f"切点（第几周）：训练 {train}，验证 {val}，测试 {test}")
    to_date = lambda i: START + dt.timedelta(days=int(i))  # noqa: E731

    daily = daily_table(users, X, obs, METRICS, START)
    wide, labels = wide_and_labels(users, X, obs, METRICS, train + [val, test], block=4, n_blocks=3,
                                   label_window=WINDOW, active_lookback=LOOKBACK, min_tenure=MIN_TENURE,
                                   to_date=to_date, static=meta)
    for name, df in [("daily", daily), ("wide", wide), ("labels", labels)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
        log(f"{name}: {df.shape} -> {out / name}.parquet")
    write_config(out, T, train, val, test)


if __name__ == "__main__":
    main()
