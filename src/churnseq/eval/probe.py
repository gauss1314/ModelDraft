"""导出用户向量与线性探针（设计文档 7.2 节）：检查阶段 A 的序列预训练有没有学到东西。

- 预训练编码器：冻结，导出 [CLS]+平均池化向量；
- 随机初始化编码器：同样导出，作为对照，判断预训练到底有没有学到东西。
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import output_dir, seq_cache_dir
from ..data.batches import BatchBuilder, iter_batches, label_samples
from ..data.build_cache import SeqStore
from ..data.timeline import TimeSplit, Timeline
from ..train.finetune import load_encoder
from ..train.pretrain import autocast, fit_or_load_preprocessor
from ..utils import get_device, log, save_json, set_seed
from .metrics import churn_metrics, format_metrics


@torch.no_grad()
def extract_embeddings(cfg, which: str = "pretrained") -> str:
    """which = pretrained | random。结果保存到 embeddings/<which>.npz。"""
    set_seed(int(cfg.seed))
    device = get_device(cfg)
    tl = Timeline.from_config(cfg)
    split = TimeSplit.from_config(cfg, tl)
    store = SeqStore(seq_cache_dir(cfg), cfg)
    prep = fit_or_load_preprocessor(cfg, store, split)
    bb = BatchBuilder(store, prep, split.seq_len, device)
    df = label_samples(cfg, store, tl, split)
    # 探针只检查阶段 A 的序列编码器
    enc = load_encoder(cfg, len(store.metrics), "pretrained" if which == "pretrained" else "scratch", device,
                       inputs=("seq",))
    enc.eval()
    U, C = df["uidx"].to_numpy(), df["cutoff"].to_numpy()
    vecs = []
    for b in iter_batches(len(U), 1024, shuffle=False):
        with autocast(cfg, device):
            _, v, _ = enc(bb.inputs(U[b], C[b]))
        vecs.append(v.float().cpu().numpy())
    emb = np.concatenate(vecs).astype(np.float32)
    path = output_dir(cfg, "embeddings") / f"{which}.npz"
    np.savez(path, emb=emb, user_id=df["user_id"].to_numpy().astype(str), cutoff=C,
             split=df["split"].to_numpy().astype(str), label=df["label"].to_numpy())
    log(f"用户向量 {emb.shape} -> {path}")
    return str(path)


def run_probe(cfg, which: str = "pretrained") -> dict:
    path = output_dir(cfg, "embeddings") / f"{which}.npz"
    if not path.exists():
        extract_embeddings(cfg, which)
    z = np.load(path, allow_pickle=False)
    emb, split, y = z["emb"], z["split"], z["label"]
    C, it = float(cfg.probe.C), int(cfg.probe.max_iter)
    try:  # scikit-learn >= 1.10 用 alpha = 1/C 代替 C
        lr = LogisticRegression(alpha=1.0 / C, max_iter=it)
    except TypeError:
        lr = LogisticRegression(C=C, max_iter=it)
    clf = make_pipeline(StandardScaler(), lr)
    clf.fit(emb[split == "train"], y[split == "train"])
    name = {"pretrained": "线性探针（预训练编码器，冻结）", "random": "线性探针（随机初始化编码器，对照）"}[which]
    res = {"name": name, "tag": f"probe_{which}"}
    for s in ["val", "test"]:
        p = clf.predict_proba(emb[split == s])[:, 1]
        res[s] = churn_metrics(y[split == s], p, cfg.eval.topk)
        log(f"[probe_{which}] {s}: {format_metrics(res[s], cfg.eval.topk)}")
    save_json(res, output_dir(cfg, "metrics") / f"probe_{which}.json")
    return res
