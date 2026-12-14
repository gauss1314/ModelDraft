"""VK-LSVD 1% 的序列稀疏度：只有周粒度（没有逐条时间戳），输入窗口 12 周。
样本和类离网标签按 prepare_vklsvd.py 的同一套规则重算（只读每周文件的 user_id 列）。

用法：python scripts/dense_seq_vk_sparsity.py --raw-dir data/raw/vklsvd/subsamples/ur0.01
输出 results/vklsvd_ur001/dense_seq/sparsity.{md,json}。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _common import ROOT

from churnseq.utils import log, save_json

SEQ, WINDOW, LOOKBACK, TENURE = 12, 4, 4, 4
CUTS = {"train": [12, 13, 14], "val": [18], "test": [22]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default=str(ROOT / "data/raw/vklsvd/subsamples/ur0.01"))
    a = p.parse_args()
    raw = Path(a.raw_dir)
    files = [raw / "train" / f"week_{i:02d}.parquet" for i in range(25)] + [raw / "validation" / "week_25.parquet"]
    counts = []
    for w, f in enumerate(files):
        u = pq.read_table(f, columns=["user_id"]).column("user_id").to_numpy()
        uu, c = np.unique(u, return_counts=True)
        counts.append(pd.DataFrame({"user_id": uu, "week": w, "views": c}))
        log(f"第 {w} 周：{len(u):,} 条曝光，{len(uu):,} 个用户")
    df = pd.concat(counts)
    users, ui = np.unique(df["user_id"].to_numpy(), return_inverse=True)
    T = len(files)
    V = np.zeros((len(users), T), np.float32)
    V[ui, df["week"].to_numpy()] = df["views"].to_numpy()
    obs = V > 0
    first = np.where(obs.any(1), obs.argmax(1), 10**9)
    rows = []
    for split, cs in CUTS.items():
        for c in cs:
            elig = obs[:, c - LOOKBACK:c].any(1) & (first <= c - TENURE)
            idx = np.nonzero(elig)[0]
            win = obs[idx, c - SEQ:c]
            vv = V[idx, c - SEQ:c]
            rows.append(pd.DataFrame({
                "split": split, "cutoff": c, "label": (~obs[idx, c:c + WINDOW].any(1)).astype(int),
                "active_weeks": win.sum(1), "views_per_week": vv.sum(1) / SEQ,
                "views_per_active_week": vv.sum(1) / np.maximum(win.sum(1), 1),
            }))
    S = pd.concat(rows, ignore_index=True)
    S["empty_week_share"] = 1 - S["active_weeks"] / SEQ
    groups = {"全部样本": S, "类离网（标签 1）": S[S["label"] == 1], "非类离网（标签 0）": S[S["label"] == 0],
              "测试集": S[S["split"] == "test"]}
    names = {"active_weeks": "窗口内活跃周数（共 12 周）", "empty_week_share": "空周占比",
             "views_per_week": "每周曝光数（按 12 周平均）", "views_per_active_week": "每个活跃周的曝光数"}
    res = {"n_samples": len(S), "overall_active_user_week_share": float(obs.mean()), "n_users": len(users)}
    for g, part in groups.items():
        res[g] = {m: {"mean": float(part[m].mean()), "p10": float(part[m].quantile(0.1)),
                      "p50": float(part[m].median()), "p90": float(part[m].quantile(0.9))} for m in names}
        res[g]["n"] = len(part)
        res[g]["label_rate"] = float(part["label"].mean())
    out = ROOT / "results" / "vklsvd_ur001" / "dense_seq"
    out.mkdir(parents=True, exist_ok=True)
    save_json(res, out / "sparsity.json")
    lines = [f"# 序列稀疏度（VK-LSVD 1%，{len(S):,} 个标签样本，输入窗口 12 周）", "",
             f"整个时间轴上，{len(users):,} 个用户 × {T} 周里有行为的用户-周占 {obs.mean():.1%}。"
             "VK 没有逐条时间戳，序列只能按周，没法像 Yambda 那样按小时或会话重新加工。", "",
             "每格是 均值 / 中位数（p10～p90）。", "", "| 指标 | " + " | ".join(groups) + " |",
             "|---|" + "---|" * len(groups)]
    for m, nm in names.items():
        f = (lambda x: f"{x:.1%}") if "share" in m else (lambda x: f"{x:,.1f}")
        lines.append(f"| {nm} | " + " | ".join(
            f"{f(res[g][m]['mean'])} / {f(res[g][m]['p50'])}（{f(res[g][m]['p10'])}～{f(res[g][m]['p90'])}）"
            for g in groups) + " |")
    (out / "sparsity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))


if __name__ == "__main__":
    main()
