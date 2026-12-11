"""GBDT 基线（设计文档 7.4 节）：只用宽表，作为所有实验的对比基准。"""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from ..config import output_dir, seq_cache_dir
from ..data.batches import label_samples
from ..data.build_cache import SeqStore
from ..data.timeline import TimeSplit, Timeline
from ..data.wide import KEYS, load_wide_table
from ..utils import log, save_json, set_seed
from .metrics import churn_metrics, format_metrics


def load_gbdt_frame(cfg):
    """标签样本 + 宽表特征。返回 (样本表, 宽表特征列名)。样本与端到端模型完全一致。"""
    tl = Timeline.from_config(cfg)
    split = TimeSplit.from_config(cfg, tl)
    store = SeqStore(seq_cache_dir(cfg), cfg)
    df = label_samples(cfg, store, tl, split)[["split", "user_id", "cutoff", "label"]]
    wide = load_wide_table(cfg, tl)
    for c in cfg.data.get("wide_categorical") or []:
        wide[c] = wide[c].astype("category")
    base = df.merge(wide, on=KEYS, how="inner")
    return base, [c for c in wide.columns if c not in KEYS]


def train_gbdt(cfg, X_tr, y_tr, X_va, y_va):
    fc = cfg.gbdt
    params = {**dict(fc.lgb_params), "seed": int(cfg.seed)}
    dtr = lgb.Dataset(X_tr, y_tr)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=int(fc.num_boost_round), valid_sets=[dva],
                     callbacks=[lgb.early_stopping(int(fc.early_stopping_rounds), verbose=False)])


def fit_and_eval(cfg, base: pd.DataFrame, cols: list[str], tag: str, name: str) -> dict:
    tr, va, te = (base[base["split"] == s] for s in ["train", "val", "test"])
    model = train_gbdt(cfg, tr[cols], tr["label"], va[cols], va["label"])
    res = {"name": name, "tag": tag, "n_features": len(cols), "best_iteration": model.best_iteration}
    scores = []
    for s, part in [("val", va), ("test", te)]:
        p = model.predict(part[cols], num_iteration=model.best_iteration)
        res[s] = churn_metrics(part["label"].to_numpy(), p, cfg.eval.topk)
        scores.append(part[["split", "user_id", "cutoff", "label"]].assign(score=p))
    sdir = output_dir(cfg, f"gbdt_{tag}")
    pd.concat(scores, ignore_index=True).to_parquet(sdir / "scores.parquet", index=False)
    gain = pd.Series(model.feature_importance("gain"), index=cols)
    seq = [c for c in cols if c.startswith("seq_")]
    res["seq_gain_share"] = float(gain[seq].sum() / gain.sum()) if seq else None
    res["top_features"] = gain.sort_values(ascending=False).head(15).round(1).to_dict()
    log(f"[{tag}] test: {format_metrics(res['test'], cfg.eval.topk)}")
    save_json(res, output_dir(cfg, "metrics") / f"{tag}.json")
    return res


def run_gbdt_baseline(cfg) -> dict:
    set_seed(int(cfg.seed))
    base, cols = load_gbdt_frame(cfg)
    return fit_and_eval(cfg, base, cols, "gbdt_wide", "GBDT（宽表，基线）")
