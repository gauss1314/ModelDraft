"""汇总 metrics/ 下所有实验的测试集指标，生成 report.md。

主表：GBDT 基线 vs 端到端 Transformer 及其消融；
附表：线性探针（检查序列预训练）与 GBDT 融合诊断。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import output_dir


def _load(mdir: Path) -> list[dict]:
    out = []
    for f in sorted(mdir.glob("*.json")):
        with open(f, encoding="utf-8") as fh:
            m = json.load(fh)
        if "test" in m:
            m["_stem"] = f.stem
            out.append(m)
    return out


def _main_rank(m) -> tuple:
    s = m["_stem"]
    if s == "gbdt_wide":
        return (0, "")
    inputs = tuple(m.get("inputs", []))
    order = {("wide", "seq"): 1, ("seq",): 2, ("wide",): 3}
    return (order.get(inputs, 4), 0 if m.get("init") == "pretrained" else 1, s)


def _rows(ms, base):
    p5 = "precision@5%"
    lines = ["| 实验 | AUC | PR-AUC | P@1% | P@5% | P@10% | R@5% | Lift@5% | P@5% 相对基线 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in ms:
        t = m["test"]
        rel = f"{(t[p5] / base[p5] - 1) * 100:+.1f}%" if base and base[p5] > 0 else "-"
        name = m["name"] + (f"，{m['folds']} 折交叉拟合，测试分数为各折平均" if m.get("folds", 1) > 1 else "")
        lines.append(f"| {name} | {t['auc']:.4f} | {t['pr_auc']:.4f} | {t['precision@1%']:.4f} | "
                     f"{t[p5]:.4f} | {t['precision@10%']:.4f} | {t['recall@5%']:.4f} | {t['lift@5%']:.2f} | {rel} |")
    return lines


def build_report(cfg) -> str:
    ms = _load(output_dir(cfg, "metrics"))
    if not ms:
        return "还没有任何实验结果。"
    main = sorted([m for m in ms if m["_stem"] == "gbdt_wide" or m["_stem"].startswith("finetune_")
                   and m.get("folds", 1) == 1], key=_main_rank)
    probes = [m for m in ms if m["_stem"].startswith("probe_")]
    diags = [m for m in ms if m["_stem"].startswith("diag_")
             or (m["_stem"].startswith("finetune_") and m.get("folds", 1) > 1)]
    base = next((m["test"] for m in ms if m["_stem"] == "gbdt_wide"), None)
    t0 = ms[0]["test"]
    lines = ["# 实验结果汇总（测试集）", "",
             f"测试集样本 {t0['n']}，离网 {t0['n_pos']}，整体离网率 {t0['base_rate']:.4f}。主指标是前 5% 命中率（P@5%）。",
             "", "## 主实验：端到端 Transformer vs. GBDT 基线", ""] + _rows(main, base)
    if probes:
        lines += ["", "## 序列预训练检查：线性探针（冻结编码器 + 逻辑回归）", ""] + _rows(probes, base)
    if diags:
        lines += ["", "## 可选诊断：序列信息融合进 GBDT（不是最终方案）", ""] + _rows(diags, base)
        shares = [f"- {m['name']}：序列特征增益占比 {m['seq_gain_share']:.1%}" for m in diags
                  if m.get("seq_gain_share") is not None]
        lines += [""] + shares
    text = "\n".join(lines) + "\n"
    (Path(cfg.paths.output_dir) / "report.md").write_text(text, encoding="utf-8")
    return text
