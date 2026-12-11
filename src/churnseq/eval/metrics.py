"""评估口径（设计文档第 8 节）：头部命中率、召回率、提升度、PR-AUC、AUC。"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _pct(k: float) -> str:
    return f"{k * 100:g}%"


def churn_metrics(y_true, score, topk=(0.01, 0.05, 0.10)) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=np.float64)
    n, n_pos = len(y), int(y.sum())
    base = n_pos / max(n, 1)
    out = {"n": n, "n_pos": n_pos, "base_rate": base}
    if 0 < n_pos < n:
        out["auc"] = float(roc_auc_score(y, s))
        out["pr_auc"] = float(average_precision_score(y, s))
    else:
        out["auc"] = out["pr_auc"] = float("nan")
    order = np.argsort(-s, kind="stable")
    for k in topk:
        m = max(1, int(round(n * k)))
        hit = int(y[order[:m]].sum())
        out[f"precision@{_pct(k)}"] = hit / m
        out[f"recall@{_pct(k)}"] = hit / max(n_pos, 1)
        out[f"lift@{_pct(k)}"] = (hit / m) / base if base > 0 else float("nan")
    return out


def format_metrics(m: dict, topk=(0.01, 0.05, 0.10)) -> str:
    parts = [f"AUC={m['auc']:.4f}", f"PR-AUC={m['pr_auc']:.4f}"]
    for k in topk:
        parts.append(f"P@{_pct(k)}={m[f'precision@{_pct(k)}']:.4f}")
    k5 = _pct(0.05)
    if f"lift@{k5}" in m:
        parts.append(f"Lift@{k5}={m[f'lift@{k5}']:.2f}")
    return " ".join(parts)
