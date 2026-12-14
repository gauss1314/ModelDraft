"""在 dense_seq_build.py 构造的序列表示上训练 Transformer（从零训练），可选同时读宽表。

用法：python scripts/dense_seq_train.py --config configs/yambda500m.yaml --rep week --inputs seq --seed 42
      --rep none --inputs wide 是纯宽表 Transformer。
模型结构和训练参数与主流程的微调一致（d=64、2 层、4 头、4 轮、按验证集 PR-AUC 选轮次、patience 2），
区别只在序列 token：每个时间桶（或会话、活跃日）的特征向量经一个线性层变成 token，加可学习位置嵌入；
变长序列（会话、活跃日）左侧补齐的位置用注意力掩码屏蔽，池化时也不算。
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import ROOT, config_from, parser

from churnseq.data.timeline import Timeline
from churnseq.data.wide import WidePreprocessor, attach_wide, feature_columns, load_wide_table, wide_tensors
from churnseq.eval.metrics import churn_metrics, format_metrics
from churnseq.models.encoders import WideTokenizer
from churnseq.models.heads import ChurnClassifier
from churnseq.utils import log, save_json


class DenseSeqEncoder(nn.Module):
    def __init__(self, f_in, L, d, n_layers, n_heads, ff_mult, wide_spec=None, use_seq=True):
        super().__init__()
        self.use_seq = use_seq
        if use_seq:
            self.proj = nn.Linear(f_in, d)
            self.pos = nn.Embedding(L, d)
            self.seq_norm = nn.LayerNorm(d)
        self.tok_wide = WideTokenizer(wide_spec, d, 0.0) if wide_spec is not None else None
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.seg = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, ff_mult * d, 0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d)
        self.out_dim = 2 * d

    def forward(self, b):
        B = b["seq"].shape[0] if self.use_seq else b["wide_num"].shape[0]
        parts, pads = [self.cls.expand(B, 1, -1)], []
        dev = self.cls.device
        pads.append(torch.zeros(B, 1, dtype=torch.bool, device=dev))
        n_w = 0
        if self.tok_wide is not None:
            w = self.tok_wide(b["wide_num"], b["wide_cat"]) + self.seg.weight[0]
            n_w = w.shape[1]
            parts.append(w)
            pads.append(torch.zeros(B, n_w, dtype=torch.bool, device=dev))
        if self.use_seq:
            x = b["seq"]
            s = self.seq_norm(self.proj(x) + self.pos(torch.arange(x.shape[1], device=dev))) + self.seg.weight[1]
            parts.append(s)
            pads.append(~b["valid"])
        pad = torch.cat(pads, 1)
        h = self.final_norm(self.encoder(torch.cat(parts, 1), src_key_padding_mask=pad if pad.any() else None))
        if self.use_seq:
            v = b["valid"].float().unsqueeze(-1)
            mean = (h[:, 1 + n_w:] * v).sum(1) / v.sum(1).clamp(min=1)
        else:
            mean = h[:, 1:1 + n_w].mean(1)
        return None, torch.cat([h[:, 0], mean], -1), None


def main():
    p = parser(__doc__)
    p.add_argument("--rep", required=True, help="序列表示名，或 none（只读宽表）")
    p.add_argument("--inputs", default="seq", choices=["seq", "wide,seq", "wide"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default=None)
    p.add_argument("--drop", default="", help="去掉的特征名，逗号分隔（做特征消融）")
    p.add_argument("--variant", default="", help="消融的名字，拼在表示名后面")
    a = p.parse_args()
    cfg = config_from(a)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dd = Path(a.data_dir or Path(cfg.paths.daily).parent / "dense_seq")
    rep_name = f"{a.rep}-{a.variant}" if a.variant else a.rep
    tag = f"{rep_name}__{a.inputs.replace(',', '+')}__s{a.seed}"
    out = Path(a.out_root or Path(cfg.paths.output_dir) / "dense_seq") / tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        log(f"{tag} 已完成，跳过")
        return
    S = pd.read_parquet(dd / "samples.parquet")
    parts = {k: np.nonzero(S["split"].to_numpy() == k)[0] for k in ["train", "val", "test"]}
    Y = S["label"].to_numpy().astype(np.float32)
    use_seq = "seq" in a.inputs
    X = V = None
    if use_seq:
        meta = json.load(open(dd / f"rep_{a.rep}.json", encoding="utf-8"))
        X = np.load(dd / f"rep_{a.rep}.npy")                               # float16，整个读进内存
        V = np.load(dd / f"rep_{a.rep}.valid.npy") if meta["variable"] else None
        drop = [d for d in a.drop.split(",") if d]
        if drop:
            unknown = set(drop) - set(meta["features"])
            if unknown:
                raise ValueError(f"没有这些特征：{unknown}")
            keep = [i for i, n in enumerate(meta["features"]) if n not in drop]
            X = np.ascontiguousarray(X[:, :, keep])
            log(f"去掉 {len(drop)} 个特征，保留 {len(keep)} 个")
        sub = rng.choice(parts["train"], min(20000, len(parts["train"])), replace=False)
        xs = X[np.sort(sub)].astype(np.float32)
        vs = V[np.sort(sub)] if V is not None else np.ones(xs.shape[:2], bool)
        mu, sd = xs[vs].mean(0), xs[vs].std(0) + 1e-3
        log(f"序列 {a.rep}：形状 {X.shape}，有效 token 占比 {vs.mean():.3f}")
    wide_spec = num = cat = None
    if "wide" in a.inputs:
        tl = Timeline.from_config(cfg)
        wide = load_wide_table(cfg, tl)
        tr_rows = S.iloc[parts["train"]][["user_id", "cutoff"]].merge(wide, on=["user_id", "cutoff"])
        nc, cc = feature_columns(cfg, wide)
        wp = WidePreprocessor.fit(tr_rows, nc, cc, int(cfg.model.get("wide_bins", 16)),
                                  cfg.data.get("wide_group_patterns") or [])
        wide_spec = wp.spec()
        num, cat = attach_wide(S[["user_id", "cutoff"]], wide, wp)

    def batch(idx):
        b = {}
        if use_seq:
            x = np.clip((X[idx].astype(np.float32) - mu) / sd, -10, 10)   # 少数比值特征长尾很重
            v = V[idx] if V is not None else np.ones(x.shape[:2], bool)
            x = x * v[..., None]
            b["seq"], b["valid"] = torch.from_numpy(x), torch.from_numpy(v)
        if num is not None:
            b.update(wide_tensors(num[idx], cat[idx], "cpu"))
        return b

    @torch.no_grad()
    def predict(model, rows):
        model.eval()
        return np.concatenate([torch.sigmoid(model(batch(rows[s:s + 1024]))).numpy()
                               for s in range(0, len(rows), 1024)])

    m, fc = cfg.model, cfg.finetune
    enc = DenseSeqEncoder(X.shape[2] if use_seq else 0, X.shape[1] if use_seq else 1, int(m.d_model),
                          int(m.n_layers), int(m.n_heads), int(m.ff_mult), wide_spec, use_seq)
    model = ChurnClassifier(enc, int(fc.head_hidden), float(fc.head_dropout), prior=float(Y[parts["train"]].mean()))
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=float(fc.lr), weight_decay=float(fc.weight_decay))
    bs, tr = int(fc.batch_size), parts["train"]
    best, best_state, bad, hist, t0 = -np.inf, None, 0, [], time.time()
    log(f"[{tag}] 参数 {n_params:,}，训练 {len(tr)}，验证 {len(parts['val'])}，测试 {len(parts['test'])}")
    for epoch in range(int(fc.epochs)):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for s in range(0, len(perm), bs):
            idx = np.sort(perm[s:s + bs])
            loss = F.binary_cross_entropy_with_logits(model(batch(idx)), torch.from_numpy(Y[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        mv = churn_metrics(Y[parts["val"]], predict(model, parts["val"]), cfg.eval.topk)
        hist.append({"epoch": epoch, "train_loss": tot / len(tr), "val": mv})
        log(f"[{tag}] epoch {epoch} loss={tot / len(tr):.4f} val: {format_metrics(mv, cfg.eval.topk)}"
            f"（{time.time() - t0:.0f}s）")
        if mv[fc.select_metric] > best:
            best, best_state, bad = mv[fc.select_metric], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= int(fc.patience):
                break
    model.load_state_dict(best_state)
    res = {"tag": tag, "rep": rep_name, "drop": a.drop, "inputs": a.inputs, "seed": a.seed, "params": n_params,
           "seconds": round(time.time() - t0, 1), "history": hist}
    sc = []
    for k in ["val", "test"]:
        pr = predict(model, parts[k])
        res[k] = churn_metrics(Y[parts[k]], pr, cfg.eval.topk)
        sc.append(S.iloc[parts[k]][["user_id", "cutoff", "split", "label"]].assign(score=pr))
        log(f"[{tag}] {k}: {format_metrics(res[k], cfg.eval.topk)}")
    pd.concat(sc).to_parquet(out / "scores.parquet", index=False)
    save_json(res, out / "metrics.json")


if __name__ == "__main__":
    main()
