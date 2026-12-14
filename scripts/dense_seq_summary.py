"""汇总序列稠密化研究的结果：各表示 × 输入方式在测试集上的指标，与 GBDT（宽表）和与"主流程同款日网格"的差值。

- 多个种子时：均值 ± 标准差，同种子配对差值的均值和 t 区间（种子数 ≥ 3 时）、胜出的种子数；
- 种子 42：测试集按样本配对 bootstrap（1,000 次）的差值 95% 区间。
输出 results/<数据集>/dense_seq/summary.{md,json}。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from _common import ROOT, config_from, parser

from churnseq.utils import log, save_json

REP_NAMES = {
    "gbdt_wide": "GBDT：宽表（基线）",
    "gbdt_wide+ev": "GBDT：宽表 + 事件级汇总",
    "gbdt_wide+week": "GBDT：宽表 + 16 周富汇总展平",
    "gbdt_wide+ev+week": "GBDT：宽表 + 事件级汇总 + 16 周富汇总",
    "none": "无序列",
    "day_base": "日网格，主流程同款指标",
    "day_rich": "日网格 + 富汇总和近期特征",
    "week": "周网格（16 周，富汇总）",
    "multires": "多分辨率（12 周 + 25 天 + 72 小时）",
    "activeday": "活跃日序列（去掉空天，带间隔）",
    "session": "会话序列（最近 128 个会话，带间隔）",
    "week-base": "周网格，只有基础汇总（消融）",
    "week-base+intensity": "周网格，基础 + 活跃强度（消融）",
    "week-base+ratio": "周网格，基础 + 比值（消融）",
    "day_rich-norecency": "日网格 + 富汇总，去掉近期特征（消融）",
}
INPUT_NAMES = {"seq": "纯序列", "wide,seq": "宽表+序列", "wide": "纯宽表 Transformer"}
METRICS = [("precision@5%", "P@5%"), ("auc", "AUC"), ("pr_auc", "PR-AUC")]


def p_at(y, s, k=0.05):
    m = max(1, int(round(len(y) * k)))
    return y[np.argsort(-s, kind="stable")[:m]].mean()


def boot(y, a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = {k: [] for k, _ in METRICS}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yy = y[i]
        out["precision@5%"].append(p_at(yy, a[i]) - p_at(yy, b[i]))
        out["auc"].append(roc_auc_score(yy, a[i]) - roc_auc_score(yy, b[i]))
        out["pr_auc"].append(average_precision_score(yy, a[i]) - average_precision_score(yy, b[i]))
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in out.items()}


def tci(d):
    d = np.asarray(d, float)
    if len(d) < 3:
        return None
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean() - h), float(d.mean() + h)]


def main():
    p = parser(__doc__)
    p.add_argument("--root", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    cfg = config_from(a)
    root = Path(a.root or Path(cfg.paths.output_dir) / "dense_seq")
    name = Path(cfg.paths.output_dir).name
    out = ROOT / "results" / name / "dense_seq"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(root.glob("*/metrics.json")):
        m = json.load(open(f, encoding="utf-8"))
        rep = m["rep"]
        inputs = "gbdt" if rep.startswith("gbdt_") else m["inputs"]
        rows.append({"rep": rep, "inputs": inputs, "seed": m["seed"], "dir": f.parent,
                     **{k: m["test"][k] for k, _ in METRICS}, "seconds": m.get("seconds")})
    R = pd.DataFrame(rows)
    gb = R[R["rep"] == "gbdt_wide"].set_index("seed")
    gbe = R[R["rep"] == "gbdt_wide+ev"].set_index("seed")
    groups = []
    for (rep, inputs), g in R.groupby(["rep", "inputs"], sort=False):
        g = g.set_index("seed")
        ent = {"rep": rep, "inputs": inputs, "name": REP_NAMES.get(rep, rep),
               "input_name": INPUT_NAMES.get(inputs, "GBDT"),
               "seeds": sorted(int(s) for s in g.index), "n_seeds": len(g)}
        for k, _ in METRICS:
            ent[k] = [float(g[k].mean()), float(g[k].std(ddof=1)) if len(g) > 1 else None]
        refs = {"gbdt": gb}
        if rep not in ("gbdt_wide", "gbdt_wide+ev"):
            refs["gbdt_ev"] = gbe
        if inputs in ("seq", "wide,seq") and rep != "day_base":
            refs["day_base"] = R[(R["rep"] == "day_base") & (R["inputs"] == inputs)].set_index("seed")
        for rname, ref in refs.items():
            if rep == "gbdt_wide" and rname == "gbdt":
                continue
            common = sorted(set(g.index) & set(ref.index))
            for k, _ in METRICS:
                d = (g.loc[common, k] - ref.loc[common, k]).to_numpy()
                ent[f"d_{rname}_{k}"] = {"mean": float(d.mean()) if len(d) else None, "ci": tci(d),
                                         "wins": int((d > 0).sum()), "n": len(d)}
            if 42 in common and rname != "gbdt_ev":
                sa = pd.read_parquet(g.loc[42, "dir"] / "scores.parquet")
                sb = pd.read_parquet(ref.loc[42, "dir"] / "scores.parquet")
                sa, sb = sa[sa["split"] == "test"], sb[sb["split"] == "test"]
                mm = sa.merge(sb, on=["user_id", "cutoff"], suffixes=("_a", "_b"))
                ent[f"boot_{rname}"] = boot(mm["label_a"].to_numpy(), mm["score_a"].to_numpy(),
                                            mm["score_b"].to_numpy(), a.n_boot)
        groups.append(ent)
        log(f"{rep} {inputs}：{len(g)} 个种子")
    save_json(groups, out / "summary.json")

    def fmt_d(e, rname, k):
        d = e.get(f"d_{rname}_{k}")
        if not d or d["mean"] is None:
            return ""
        p5 = k == "precision@5%"
        s = f"{d['mean']:+.3f}" if p5 else f"{d['mean']:+.4f}"
        if d["ci"]:
            lo, hi = d["ci"]
            s += f"（{lo:+.3f}，{hi:+.3f}）" if p5 else f"（{lo:+.4f}，{hi:+.4f}）"
        elif f"boot_{rname}" in e:
            lo, hi = e[f"boot_{rname}"][k]
            s += f"［{lo:+.3f}，{hi:+.3f}］" if p5 else f"［{lo:+.4f}，{hi:+.4f}］"
        return s + f" {d['wins']}/{d['n']}"

    order = list(REP_NAMES)
    groups.sort(key=lambda e: ({"gbdt": 0, "wide": 1, "seq": 2, "wide,seq": 3}[e["inputs"]], order.index(e["rep"]) if e["rep"] in order else 99))
    lines = [f"# 序列稠密化研究：{name} 测试集结果", "",
             "均值 ± 标准差（多个种子时）。差值列：同种子配对差值的均值；种子数 ≥ 3 时圆括号里是 t 分布 95% 区间，"
             f"否则方括号里是种子 42 在测试集上按样本 bootstrap（{a.n_boot:,} 次）的 95% 区间；最后的 a/b 是 b 个种子里有 a 个差值为正。",
             "", "| 输入 | 序列表示 | 种子数 | P@5% | AUC | PR-AUC | P@5% − GBDT | AUC − GBDT | PR-AUC − GBDT |"
             " P@5% − 日网格同款 | PR-AUC − 日网格同款 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in groups:
        cells = []
        for k, _ in METRICS:
            mu, sd = e[k]
            cells.append(f"{mu:.4f}" + (f" ± {sd:.4f}" if sd is not None else ""))
        lines.append(f"| {e['input_name']} | {e['name']} | {e['n_seeds']} | " + " | ".join(cells) + " | "
                     + " | ".join(fmt_d(e, "gbdt", k) for k, _ in METRICS) + " | "
                     + fmt_d(e, "day_base", "precision@5%") + " | " + fmt_d(e, "day_base", "pr_auc") + " |")
    lines += ["", "## 和喂了同样信息的 GBDT（宽表 + 事件级汇总）比", "",
              "同种子配对差值的均值，种子数 ≥ 3 时带 t 分布 95% 区间；a/b 同上。只有一个种子的行不给区间。", "",
              "| 输入 | 序列表示 | 种子数 | P@5% 差 | AUC 差 | PR-AUC 差 |", "|---|---|---|---|---|---|"]
    for e in groups:
        if f"d_gbdt_ev_precision@5%" not in e or not e["d_gbdt_ev_precision@5%"]["n"]:
            continue
        lines.append(f"| {e['input_name']} | {e['name']} | {e['d_gbdt_ev_precision@5%']['n']} | "
                     + " | ".join(fmt_d(e, "gbdt_ev", k) for k, _ in METRICS) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))


if __name__ == "__main__":
    main()
