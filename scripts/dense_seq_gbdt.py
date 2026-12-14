"""GBDT 对照：宽表，以及宽表 + 稠密序列里提取的信息，用来判断"新信息本身有没有用"。

特征集：
- wide        宽表（主流程的 GBDT 基线）
- wide+ev     宽表 + 事件级汇总（距上次事件几小时、近 7/28 天会话数和活跃小时数、会话间隔、跳过率等 19 个）
- wide+week   宽表 + 把 16 周富汇总序列展平（16 周 × 17 个特征）
- wide+ev+week
用法：python scripts/dense_seq_gbdt.py --config configs/yambda500m.yaml --sets wide wide+ev --seeds 42 1 2
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from _common import config_from, parser

from churnseq.data.timeline import Timeline
from churnseq.data.wide import load_wide_table
from churnseq.eval.metrics import churn_metrics, format_metrics
from churnseq.utils import log, save_json


def main():
    p = parser(__doc__)
    p.add_argument("--sets", nargs="+", default=["wide", "wide+ev", "wide+week", "wide+ev+week"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default=None)
    a = p.parse_args()
    cfg = config_from(a)
    dd = Path(a.data_dir or Path(cfg.paths.daily).parent / "dense_seq")
    root = Path(a.out_root or Path(cfg.paths.output_dir) / "dense_seq")
    S = pd.read_parquet(dd / "samples.parquet")
    wide = load_wide_table(cfg, Timeline.from_config(cfg))
    base = S[["user_id", "cutoff", "split", "label"]].merge(wide, on=["user_id", "cutoff"], how="left")
    wcols = [c for c in wide.columns if c not in ("user_id", "cutoff")]
    ev = pd.read_parquet(dd / "event_feats.parquet")
    assert (ev["row"].to_numpy() == np.arange(len(S))).all()
    ecols = [c for c in ev.columns if c != "row"]
    meta = json.load(open(dd / "rep_week.json", encoding="utf-8"))
    wk = np.load(dd / "rep_week.npy", mmap_mode="r")
    keep = [i for i, n in enumerate(meta["features"]) if not n.startswith(("hod_", "dow_", "log_hours", "log_width"))]
    wflat = np.asarray(wk[:, :, keep], dtype=np.float32).reshape(len(S), -1)
    kcols = [f"wk{w:02d}_{meta['features'][i]}" for w in range(wk.shape[1]) for i in keep]
    full = pd.concat([base, ev[ecols], pd.DataFrame(wflat, columns=kcols)], axis=1)
    sets = {"wide": wcols, "wide+ev": wcols + ecols, "wide+week": wcols + kcols, "wide+ev+week": wcols + ecols + kcols}
    tr, va, te = (full[full["split"] == s] for s in ["train", "val", "test"])
    for name in a.sets:
        cols = sets[name]
        for seed in a.seeds:
            tag = f"gbdt_{name}__s{seed}"
            out = root / tag
            if (out / "metrics.json").exists():
                log(f"{tag} 已完成，跳过")
                continue
            out.mkdir(parents=True, exist_ok=True)
            params = {**dict(cfg.gbdt.lgb_params), "seed": seed, "num_threads": 4}
            dtr = lgb.Dataset(tr[cols], tr["label"])
            dva = lgb.Dataset(va[cols], va["label"], reference=dtr)
            model = lgb.train(params, dtr, num_boost_round=int(cfg.gbdt.num_boost_round), valid_sets=[dva],
                              callbacks=[lgb.early_stopping(int(cfg.gbdt.early_stopping_rounds), verbose=False)])
            res = {"tag": tag, "rep": f"gbdt_{name}", "inputs": name, "seed": seed, "n_features": len(cols),
                   "best_iteration": model.best_iteration}
            sc = []
            for k, part in [("val", va), ("test", te)]:
                pr = model.predict(part[cols], num_iteration=model.best_iteration)
                res[k] = churn_metrics(part["label"].to_numpy(), pr, cfg.eval.topk)
                sc.append(part[["user_id", "cutoff", "split", "label"]].assign(score=pr))
            gain = pd.Series(model.feature_importance("gain"), index=cols)
            res["gain_share_new"] = float(gain[[c for c in cols if c not in wcols]].sum() / gain.sum())
            res["top_features"] = gain.sort_values(ascending=False).head(15).round(1).to_dict()
            log(f"[{tag}] test: {format_metrics(res['test'], cfg.eval.topk)}，新特征增益占比 {res['gain_share_new']:.3f}")
            pd.concat(sc).to_parquet(out / "scores.parquet", index=False)
            save_json(res, out / "metrics.json")


if __name__ == "__main__":
    main()
