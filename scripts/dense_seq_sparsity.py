"""量化主流程序列的稀疏程度：每个标签样本 112 天输入窗口里有多少天、多少小时有行为，会话有多少，
按类离网/非类离网分开。输出 results/<数据集>/dense_seq/sparsity.{md,json}。

用法：python scripts/dense_seq_sparsity.py --config configs/yambda500m.yaml
"""

from pathlib import Path

import numpy as np
import pandas as pd

from _common import ROOT, config_from, parser

from churnseq.utils import log, save_json


def q(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return {"mean": float(x.mean()), "p10": float(np.quantile(x, 0.1)), "p50": float(np.quantile(x, 0.5)),
            "p90": float(np.quantile(x, 0.9))}


def main():
    p = parser(__doc__)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    cfg = config_from(a)
    dd = Path(a.data_dir or Path(cfg.paths.daily).parent / "dense_seq")
    name = Path(cfg.paths.output_dir).name
    out = Path(a.out or ROOT / "results" / name / "dense_seq")
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_parquet(dd / "samples.parquet")
    st = pd.read_parquet(dd / "sample_stats.parquet")
    df = pd.concat([S, st.drop(columns="row")], axis=1)
    W = 112
    df["empty_day_share"] = 1 - df["active_days"] / W
    df["active_hour_share"] = df["active_hours"] / (W * 24)
    df["events_per_day"] = df["events"] / W
    df["events_per_active_day"] = df["events"] / df["active_days"].clip(lower=1)
    df["active_hours_per_active_day"] = df["active_hours"] / df["active_days"].clip(lower=1)
    df["sessions_per_active_day"] = df["sessions"] / df["active_days"].clip(lower=1)
    metrics = ["active_days", "empty_day_share", "active_hour_share", "events_per_day", "events_per_active_day",
               "active_hours_per_active_day", "sessions", "sessions_per_active_day", "first_active_day_in_window",
               "hours_since_last_event", "median_session_gap_h"]
    res = {"n_samples": len(df), "window_days": W}
    groups = {"全部样本": df, "类离网（标签 1）": df[df["label"] == 1], "非类离网（标签 0）": df[df["label"] == 0],
              "测试集": df[df["split"] == "test"]}
    for g, part in groups.items():
        res[g] = {m: q(part[m]) for m in metrics}
        res[g]["n"] = len(part)
        res[g]["share_lt_14_active_days"] = float((part["active_days"] < 14).mean())
        res[g]["share_sessions_gt_128"] = float(part["sessions_capped"].mean())
        res[g]["share_full_window_history"] = float((part["first_active_day_in_window"] == 0).mean())
    # 全体用户 × 天：整个时间轴上有行为的用户-天占比
    d = pd.read_parquet(cfg.paths.daily, columns=["user_id"])
    n_users = d["user_id"].nunique()
    res["overall_active_user_day_share"] = len(d) / (n_users * int(cfg.data.num_days))
    res["overall_users"] = int(n_users)
    save_json(res, out / "sparsity.json")

    names = {"active_days": "窗口内活跃天数", "empty_day_share": "空天占比（日网格里没有任何行为的天）",
             "active_hour_share": "活跃小时占比（2,688 小时里有行为的）", "events_per_day": "每天事件数（按 112 天平均）",
             "events_per_active_day": "每个活跃天的事件数", "active_hours_per_active_day": "每个活跃天的活跃小时数",
             "sessions": "窗口内会话数（间隔 > 30 分钟切开）", "sessions_per_active_day": "每个活跃天的会话数",
             "first_active_day_in_window": "窗口里第一次活跃是第几天（0 = 窗口开头就有）",
             "hours_since_last_event": "截止时距上次事件的小时数", "median_session_gap_h": "会话间隔中位数（小时）"}
    lines = [f"# 序列稀疏度（{name}，{len(df):,} 个标签样本，输入窗口 {W} 天）", "",
             f"整个时间轴上，{n_users:,} 个用户 × {cfg.data.num_days} 天里有行为的用户-天占 "
             f"{res['overall_active_user_day_share']:.1%}。", "",
             "每格是 均值 / 中位数（p10～p90）。", "",
             "| 指标 | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for m in metrics:
        cells = []
        for g in groups:
            v = res[g][m]
            f = (lambda x: f"{x:.1%}") if "share" in m else (lambda x: f"{x:,.1f}")
            cells.append(f"{f(v['mean'])} / {f(v['p50'])}（{f(v['p10'])}～{f(v['p90'])}）")
        lines.append(f"| {names[m]} | " + " | ".join(cells) + " |")
    for key, label in [("share_lt_14_active_days", "活跃天数 < 14 的样本占比"),
                       ("share_sessions_gt_128", "窗口内会话超过 128 个的样本占比"),
                       ("share_full_window_history", "窗口第一天就有行为的样本占比")]:
        lines.append(f"| {label} | " + " | ".join(f"{res[g][key]:.1%}" for g in groups) + " |")
    (out / "sparsity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))


if __name__ == "__main__":
    main()
