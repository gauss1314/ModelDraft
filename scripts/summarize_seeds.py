"""汇总多个随机种子的结果：每个模型的均值和标准差，以及按种子配对后相对 GBDT 的差值和 95% 区间。

用法：python scripts/summarize_seeds.py --config <配置> --seeds 42 1 2 3 4 [--base-seed 42]
种子 s 的结果在 <output_dir>_seed<s>/metrics/；--base-seed 指定的种子用 <output_dir>/metrics/（即单种子那次的结果）。
配对区间用 t 分布（自由度 = 种子数 − 1）：同一个种子下模型和 GBDT 的指标相减，再对各种子的差值求均值和区间。
它反映的是换随机种子带来的波动，不包含测试样本的抽样误差（那部分见 compare_bootstrap.py）。
结果写到 <output_dir>/seeds_summary.md 和 seeds_summary.json，并打印。
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

from _common import config_from, parser

from churnseq.utils import save_json

METRICS = [("precision@5%", "P@5%"), ("auc", "AUC"), ("pr_auc", "PR-AUC")]
ORDER = ["gbdt_wide", "finetune_transformer_wide+seq_pretrained", "finetune_transformer_wide+seq_scratch",
         "finetune_transformer_seq_pretrained", "finetune_transformer_wide_scratch", "probe_pretrained", "probe_random"]


def main():
    p = parser(__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--base-seed", type=int, default=None)
    a = p.parse_args()
    cfg = config_from(a)
    base = Path(cfg.paths.output_dir)
    runs = {}
    for s in a.seeds:
        mdir = (base if s == a.base_seed else Path(f"{base}_seed{s}")) / "metrics"
        runs[s] = {}
        for stem in ORDER:
            f = mdir / f"{stem}.json"
            if f.exists():
                runs[s][stem] = json.load(open(f, encoding="utf-8"))
    names = {stem: next((r[stem]["name"] for r in runs.values() if stem in r), stem) for stem in ORDER}
    out = {"seeds": a.seeds, "models": {}}
    lines = [f"# 多种子汇总（种子 {', '.join(map(str, a.seeds))}）", "",
             "均值 ± 标准差；差值是同一种子下模型减 GBDT，再对各种子取均值，区间按 t 分布（自由度 = 种子数 − 1）。", "",
             "| 实验 | 种子数 | " + " | ".join(f"{t}" for _, t in METRICS) + " | " +
             " | ".join(f"{t} − GBDT（95% 区间）" for _, t in METRICS) + " | P@5% 高于 GBDT 的种子数 |",
             "|---|---|" + "---|" * (2 * len(METRICS) + 1)]
    for stem in ORDER:
        seeds = [s for s in a.seeds if stem in runs[s]]
        if not seeds:
            continue
        rec = {"name": names[stem], "seeds": seeds}
        cells, dcells = [], []
        for key, title in METRICS:
            v = np.array([runs[s][stem]["test"][key] for s in seeds])
            rec[key] = {"values": v.tolist(), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
            cells.append(f"{v.mean():.4f} ± {rec[key]['std']:.4f}" if len(v) > 1 else f"{v.mean():.4f}")
            paired = [s for s in seeds if "gbdt_wide" in runs[s]]
            if stem != "gbdt_wide" and len(paired) > 1:
                d = np.array([runs[s][stem]["test"][key] - runs[s]["gbdt_wide"]["test"][key] for s in paired])
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                rec[f"diff_{key}"] = {"values": d.tolist(), "mean": float(d.mean()),
                                      "lo": float(d.mean() - half), "hi": float(d.mean() + half)}
                dcells.append(f"{d.mean():+.4f}（{d.mean() - half:+.4f}，{d.mean() + half:+.4f}）")
            elif stem != "gbdt_wide" and len(paired) == 1:
                d1 = runs[paired[0]][stem]["test"][key] - runs[paired[0]]["gbdt_wide"]["test"][key]
                dcells.append(f"{d1:+.4f}（单种子）")
            else:
                dcells.append("—")
        if stem != "gbdt_wide" and "diff_precision@5%" in rec:
            wins = int((np.array(rec["diff_precision@5%"]["values"]) > 0).sum())
            win_cell = f"{wins}/{len(rec['diff_precision@5%']['values'])}"
        else:
            win_cell = "—"
        lines.append(f"| {names[stem]} | {len(seeds)} | " + " | ".join(cells) + " | " + " | ".join(dcells) +
                     f" | {win_cell} |")
        out["models"][stem] = rec
    text = "\n".join(lines) + "\n"
    base.mkdir(parents=True, exist_ok=True)
    (base / "seeds_summary.md").write_text(text, encoding="utf-8")
    save_json(out, base / "seeds_summary.json")
    print(text)


if __name__ == "__main__":
    main()
