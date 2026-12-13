"""在已转换好的 Yambda 数据上做两道"更难的题"，检验端到端模型和 GBDT 的差距会不会拉大。

两道题都不改原始数据和原有结果，各自写到新的 data/ 目录和配置：

  active：只保留截止日前 N 天内有行为的样本（默认 7 天，即"这周还在用"的用户），训练和评估都只看这些人。
          这样"距上次活跃多久"几乎不再泄露答案。切点、标签和原配置完全一样，只是少了已经沉寂的人。
          预训练不看标签，时间范围也一样，所以可以直接复用原配置的预训练权重（见 --reuse-pretrain-from）。

  gap：  提前更久预测。标签 = 截止日后第 gap+1 天起的 30 天内无任何行为（默认 gap=60，即预测第 3 个月），
          间隔期内的行为不影响标签。Yambda 可用的标签区间只到第 286 天，输入要 112 天历史，
          放不下"各段标签窗口互不越过下一段切点"的严格切分，所以用 allow_label_overlap：
          训练、验证的标签窗口可以越过验证/测试切点，但都在测试标签窗口开始前结束。
          预训练数据用到测试切点为止（默认只到验证切点，切点太少）。

用法：
  python scripts/make_yambda_variants.py active --base-config configs/yambda500m.yaml --active-days 7
  python scripts/make_yambda_variants.py gap --base-config configs/yambda500m.yaml --gap 60
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churnseq.data.public import dense_from_long, wide_and_labels  # noqa: E402
from churnseq.utils import log  # noqa: E402

BLOCK, N_BLOCKS, LOOKBACK, MIN_TENURE = 7, 16, 28, 30


def load_base(path: str):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    return cfg, {k: Path(v) for k, v in cfg["paths"].items() if k != "output_dir"}


def write_cfg(cfg: dict, name: str, header: str) -> Path:
    out = ROOT / "configs" / f"{name}.yaml"
    with open(out, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    log(f"配置 -> {out}")
    return out


def link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def make_active(a):
    cfg, paths = load_base(a.base_config)
    base_name = Path(a.base_config).stem
    name = f"{base_name}_active{a.active_days}"
    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    wide = pd.read_parquet(paths["wide"])
    labels = pd.read_parquet(paths["labels"])
    days_since = BLOCK * N_BLOCKS - 1 - wide["steps_since_last"]   # 0 = 截止日前一天有行为
    keep = wide.loc[days_since < a.active_days, ["user_id", "cutoff_date"]]
    w = wide.merge(keep, on=["user_id", "cutoff_date"])
    lab = labels.merge(keep, on=["user_id", "cutoff_date"])
    for c, g in lab.groupby("cutoff_date"):
        n0 = (labels["cutoff_date"] == c).sum()
        log(f"  切点 {c.date()}：保留 {len(g):,} / {n0:,}，类离网率 {g['churn'].mean():.4f}，正例 {g['churn'].sum():,}")
    w.to_parquet(out / "wide.parquet", index=False)
    lab.to_parquet(out / "labels.parquet", index=False)
    link(paths["daily"], out / "daily.parquet")
    cfg["paths"].update({"daily": str(out.relative_to(ROOT) / "daily.parquet"),
                         "wide": str(out.relative_to(ROOT) / "wide.parquet"),
                         "labels": str(out.relative_to(ROOT) / "labels.parquet"),
                         "output_dir": f"outputs/{name}"})
    write_cfg(cfg, name, f"# 由 scripts/make_yambda_variants.py active 生成：{base_name} 只保留截止日前 "
                         f"{a.active_days} 天内有行为的样本，其余同原配置。\n")


def make_gap(a):
    cfg, paths = load_base(a.base_config)
    base_name = Path(a.base_config).stem
    name = f"{base_name}_gap{a.gap}"
    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    window, seq_len = int(cfg["time"]["label_window"]), int(cfg["time"]["seq_len"])
    metrics = list(cfg["data"]["metrics"])
    start = dt.date.fromisoformat(str(cfg["data"]["start_date"]))
    daily = pd.read_parquet(paths["daily"])
    daily["step"] = (pd.to_datetime(daily["stat_date"]) - pd.Timestamp(start)).dt.days
    users, X, obs = dense_from_long(daily, "user_id", "step", metrics)
    del daily
    T = X.shape[1]
    last = np.where(obs.any(1), T - 1 - np.argmax(obs[:, ::-1], 1), -1)
    label_end = int(last.min())
    test = label_end - a.gap - window
    val = test - window
    hist = max(seq_len, BLOCK * N_BLOCKS)
    train = sorted(c for c in range(val - a.train_stride, hist - 1, -a.train_stride))
    log(f"用户 {len(users):,}，{T} 天，标签区间截止第 {label_end} 天；间隔 {a.gap} 天，标签窗口 {window} 天")
    log(f"切点（第几天）：训练 {train}，验证 {val}，测试 {test}")
    if not train:
        raise SystemExit("没有可用的训练切点")
    to_date = lambda i: start + dt.timedelta(days=int(i))  # noqa: E731
    wide, labels = wide_and_labels(users, X, obs, metrics, train + [val, test], block=BLOCK, n_blocks=N_BLOCKS,
                                   label_window=window, label_gap=a.gap, active_lookback=LOOKBACK,
                                   min_tenure=MIN_TENURE, to_date=to_date)
    wide.to_parquet(out / "wide.parquet", index=False)
    labels.to_parquet(out / "labels.parquet", index=False)
    link(paths["daily"], out / "daily.parquet")
    d = lambda i: str(to_date(i))  # noqa: E731
    cfg["paths"].update({"daily": str(out.relative_to(ROOT) / "daily.parquet"),
                         "wide": str(out.relative_to(ROOT) / "wide.parquet"),
                         "labels": str(out.relative_to(ROOT) / "labels.parquet"),
                         "output_dir": f"outputs/{name}"})
    cfg["time"].update({"label_gap": a.gap, "allow_label_overlap": True,
                        "train_cutoffs": [d(c) for c in train], "val_cutoff": d(val), "test_cutoff": d(test)})
    # 默认预训练只用到验证切点（第 166 天），只有 4 个预训练切点；放宽到测试切点，所有输入仍早于测试切点，
    # 不碰任何测试标签（验证标签窗口会进入预训练数据，只影响早停用的验证指标）。
    cfg["pretrain"]["end_date"] = d(test)
    write_cfg(cfg, name, f"# 由 scripts/make_yambda_variants.py gap 生成：{base_name} 提前预测，"
                         f"标签 = 截止日后第 {a.gap + 1}～{a.gap + window} 天无任何行为。\n"
                         "# 数据不够把各段标签窗口排开，训练/验证标签窗口会越过后面的切点，但都在测试标签窗口之前结束。\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variant", choices=["active", "gap"])
    p.add_argument("--base-config", default="configs/yambda500m.yaml")
    p.add_argument("--active-days", type=int, default=7, help="active：只保留截止日前这么多天内有行为的样本")
    p.add_argument("--gap", type=int, default=60, help="gap：截止日和标签窗口之间隔开的天数")
    p.add_argument("--train-stride", type=int, default=12, help="gap：训练切点间隔（天）")
    a = p.parse_args()
    make_active(a) if a.variant == "active" else make_gap(a)


if __name__ == "__main__":
    main()
