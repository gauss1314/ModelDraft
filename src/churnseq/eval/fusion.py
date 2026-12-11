"""可选诊断：把序列模型的向量或分数加进 GBDT（设计文档 8 节）。

这不是最终方案。它只回答一个问题：纯序列模型有没有学到宽表里没有的信息？
- 加了以后 GBDT 稳定变好：序列里有宽表没有的信息，端到端模型理应能用上它；
- 没有变化：日级数据在现有指标上没有新信息，再调端到端模型的结构意义不大，应该先加新的数据源。

三组诊断实验（同一组 GBDT 超参数，与基线比较）：
- diag_gbdt_wide_emb        宽表 + 阶段 A 预训练向量（PCA 降维，只在训练集上拟合；不用标签，最安全）
- diag_gbdt_wide_score      宽表 + 纯序列微调模型的折外分数（必须交叉拟合，否则泄露标签）
- diag_gbdt_wide_emb_score  宽表 + 两者
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..config import output_dir
from ..data.wide import KEYS
from ..utils import log, set_seed
from .gbdt import fit_and_eval, load_gbdt_frame


def run_fusion(cfg, finetune_tag: str | None = None) -> dict:
    set_seed(int(cfg.seed))
    base, wide_cols = load_gbdt_frame(cfg)
    feats = {}

    emb_path = output_dir(cfg, "embeddings") / "pretrained.npz"
    emb_cols = []
    if emb_path.exists():
        z = np.load(emb_path, allow_pickle=False)
        e = pd.DataFrame({"user_id": z["user_id"], "cutoff": z["cutoff"]})
        k = min(int(cfg.diagnostics.embed_pca_dim), z["emb"].shape[1])
        pca = PCA(n_components=k, random_state=int(cfg.seed)).fit(z["emb"][z["split"] == "train"])
        emb_cols = [f"seq_emb_{i:02d}" for i in range(k)]
        e[emb_cols] = pca.transform(z["emb"])
        base = base.merge(e, on=KEYS, how="left")
        feats["diag_gbdt_wide_emb"] = ("诊断：GBDT（宽表 + 预训练序列向量）", wide_cols + emb_cols)
    else:
        log(f"没有找到 {emb_path}，跳过向量诊断（先运行 linear_probe.py）")

    if finetune_tag:
        s = pd.read_parquet(output_dir(cfg, f"finetune_{finetune_tag}") / "scores.parquet")
        if not bool(s["oof"].iloc[0]):
            raise ValueError("微调分数不是交叉拟合得到的（需要 finetune.oof_folds > 1），直接融合会泄露标签")
        s = s[["user_id", "cutoff", "score"]].rename(columns={"score": "seq_score"})
        s["user_id"] = np.asarray(s["user_id"]).astype(str)
        base = base.merge(s, on=KEYS, how="left")
        feats["diag_gbdt_wide_score"] = ("诊断：GBDT（宽表 + 纯序列模型折外分数）", wide_cols + ["seq_score"])
        if emb_cols:
            feats["diag_gbdt_wide_emb_score"] = ("诊断：GBDT（宽表 + 向量 + 折外分数）", wide_cols + emb_cols + ["seq_score"])

    return {tag: fit_and_eval(cfg, base, cols, tag, name) for tag, (name, cols) in feats.items()}
