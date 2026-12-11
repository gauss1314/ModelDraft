"""测试集上各模型与 GBDT 基线的配对比较：按用户重采样（bootstrap），给出前 k% 命中率等指标差值的 95% 区间。

公开数据集的测试集只有几千到几万个样本，前 5% 只有几百人，几个百分点的差距可能只是噪声。
这里对同一批测试样本做配对重采样，判断差距是否稳定。

用法：python scripts/compare_bootstrap.py --config <配置> [--n-boot 1000]
需要先跑完 gbdt_baseline.py 和 finetune.py（它们会把分数写到 <output_dir>/*/scores.parquet）。
结果写到 <output_dir>/metrics/bootstrap_vs_gbdt.json，并打印一张表。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from _common import config_from, parser

from churnseq.config import output_dir
from churnseq.utils import save_json

KEYS = ["user_id", "cutoff"]


def precision_at(y, s, k):
    n = max(1, int(round(len(y) * k)))
    idx = np.argpartition(-s, n - 1)[:n]
    return y[idx].mean()


def metrics(y, s):
    return {"auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "p@1%": precision_at(y, s, 0.01), "p@5%": precision_at(y, s, 0.05), "p@10%": precision_at(y, s, 0.10)}


def main():
    p = parser(__doc__)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    cfg = config_from(a)
    root = Path(cfg.paths.output_dir)
    base_path = root / "gbdt_gbdt_wide" / "scores.parquet"
    if not base_path.exists():
        raise SystemExit(f"找不到 GBDT 分数 {base_path}，请先跑 scripts/gbdt_baseline.py")
    base = pd.read_parquet(base_path)
    base = base[base["split"] == "test"][KEYS + ["label", "score"]].rename(columns={"score": "gbdt"})
    base["user_id"] = base["user_id"].astype(str)
    models = {}
    for f in sorted(root.glob("finetune_*/scores.parquet")):
        d = pd.read_parquet(f)
        d = d[d["split"] == "test"][KEYS + ["score"]]
        d["user_id"] = d["user_id"].astype(str)
        models[f.parent.name.removeprefix("finetune_")] = d
    df = base
    for name, d in models.items():
        df = df.merge(d.rename(columns={"score": name}), on=KEYS, how="inner")
    if len(df) != len(base):
        raise SystemExit(f"测试样本对不上：GBDT {len(base)} 行，合并后 {len(df)} 行")

    y = df["label"].to_numpy()
    users, uidx = np.unique(df["user_id"].to_numpy(), return_inverse=True)
    rows = np.split(np.argsort(uidx, kind="stable"), np.cumsum(np.bincount(uidx))[:-1])
    rng = np.random.default_rng(int(cfg.seed))
    point = {c: metrics(y, df[c].to_numpy()) for c in ["gbdt", *models]}
    boots = {c: [] for c in models}
    for _ in range(a.n_boot):
        pick = rng.integers(0, len(users), len(users))
        idx = np.concatenate([rows[i] for i in pick])
        yb = y[idx]
        mb = metrics(yb, df["gbdt"].to_numpy()[idx])
        for c in models:
            m = metrics(yb, df[c].to_numpy()[idx])
            boots[c].append({k: m[k] - mb[k] for k in m})
    out = {"n_test": int(len(df)), "n_users": int(len(users)), "n_boot": a.n_boot,
           "positive_rate": float(y.mean()), "point": point, "diff_vs_gbdt": {}}
    print(f"测试样本 {len(df)}，用户 {len(users)}，类离网率 {y.mean():.4f}，bootstrap {a.n_boot} 次（按用户重采样）")
    print(f"{'模型':<36}{'P@5%':>8}{'差值':>9}{'95% 区间':>20}{'AUC 差值':>10}{'95% 区间':>20}")
    print(f"{'gbdt_wide':<36}{point['gbdt']['p@5%']:>8.4f}")
    for c in models:
        b = pd.DataFrame(boots[c])
        res = {}
        for k in b.columns:
            lo, hi = np.percentile(b[k], [2.5, 97.5])
            res[k] = {"diff": point[c][k] - point["gbdt"][k], "lo": float(lo), "hi": float(hi)}
        out["diff_vs_gbdt"][c] = res
        r5, ra = res["p@5%"], res["auc"]
        print(f"{c:<36}{point[c]['p@5%']:>8.4f}{r5['diff']:>+9.4f}   [{r5['lo']:+.4f}, {r5['hi']:+.4f}]"
              f"{ra['diff']:>+10.4f}   [{ra['lo']:+.4f}, {ra['hi']:+.4f}]")
    save_json(out, output_dir(cfg, "metrics") / "bootstrap_vs_gbdt.json")


if __name__ == "__main__":
    main()
