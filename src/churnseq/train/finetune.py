"""离网标签微调（设计文档第 7 节）。

主实验是端到端模型：inputs = wide + seq，一个 Transformer 同时读宽表字段和日级序列。
消融：inputs = seq（纯序列）、inputs = wide（只读宽表的 Transformer，对应"宽表上 Transformer 不如 GBDT"的现状）。
init = pretrained 时加载预训练权重（读宽表时优先用联合预训练 encoder_joint.pt），scratch 时随机初始化。
oof_folds > 1 时按用户交叉拟合，训练集分数是折外分数，只有融合诊断（fusion.py）需要。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..config import output_dir, seq_cache_dir
from ..data.batches import BatchBuilder, iter_batches, label_samples
from ..data.build_cache import SeqStore
from ..data.timeline import TimeSplit, Timeline
from ..data.wide import attach_wide, fit_or_load_wide_preprocessor, load_wide_table, wide_tensors
from ..eval.metrics import churn_metrics, format_metrics
from ..models.encoders import build_encoder
from ..models.heads import ChurnClassifier
from ..utils import get_device, log, save_json, set_seed
from .pretrain import autocast, fit_or_load_preprocessor

INPUT_NAMES = {("wide", "seq"): "宽表+序列", ("seq",): "纯序列", ("wide",): "纯宽表"}


def parse_inputs(inputs) -> tuple:
    if isinstance(inputs, str):
        inputs = inputs.replace("+", ",").split(",")
    s = {x.strip() for x in inputs if x.strip()}
    if not s or not s <= {"wide", "seq"}:
        raise ValueError(f"inputs 只能是 wide、seq 或两者：{inputs}")
    return tuple(x for x in ("wide", "seq") if x in s)


def load_encoder(cfg, n_metrics: int, init: str, device, inputs=("seq",), wide_spec=None) -> torch.nn.Module:
    """建编码器；init=pretrained 时加载预训练权重，宽表 token 部分没有预训练过的就保持随机初始化。"""
    enc = build_encoder(cfg, n_metrics, inputs, wide_spec)
    if init == "pretrained":
        pdir = output_dir(cfg, "pretrain")
        path = pdir / "encoder_joint.pt"
        if "wide" not in inputs or not path.exists():
            path = pdir / "encoder.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["model_cfg"] != dict(cfg.model):
            raise ValueError(f"预训练编码器的结构 {ck['model_cfg']} 与当前配置 {dict(cfg.model)} 不一致")
        missing, unexpected = enc.load_state_dict(ck["encoder"], strict=False)
        bad = [k for k in missing if not k.startswith("tok_wide.")]
        if bad:
            raise ValueError(f"预训练权重缺少这些参数：{bad[:5]}")
        log(f"加载预训练权重 {path.name}；未加载（随机初始化）{len(missing)} 个，忽略 {len(unexpected)} 个")
    elif init != "scratch":
        raise ValueError("init 只能是 pretrained 或 scratch")
    return enc.to(device)


@dataclass
class Samples:
    """一组样本：序列下标、截止日、标签，以及（可选的）对齐好的宽表特征。"""
    df: pd.DataFrame
    num: np.ndarray | None = None
    cat: np.ndarray | None = None

    def __len__(self):
        return len(self.df)

    def take(self, idx) -> "Samples":
        return Samples(self.df.iloc[idx].reset_index(drop=True),
                       None if self.num is None else self.num[idx],
                       None if self.cat is None else self.cat[idx])

    def batch(self, bb: BatchBuilder, idx, device) -> dict:
        b = bb.inputs(self.df["uidx"].to_numpy()[idx], self.df["cutoff"].to_numpy()[idx])
        if self.num is not None:
            b.update(wide_tensors(self.num[idx], self.cat[idx], device))
        return b

    @property
    def y(self) -> np.ndarray:
        return self.df["label"].to_numpy()


@torch.no_grad()
def predict(model, bb: BatchBuilder, s: Samples, bs: int, cfg, device) -> np.ndarray:
    model.eval()
    out = []
    for b in iter_batches(len(s), bs, shuffle=False):
        with autocast(cfg, device):
            out.append(torch.sigmoid(model(s.batch(bb, b, device)).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_one(cfg, bb, n_metrics, tr: Samples, va: Samples, init, inputs, wide_spec, device, seed: int):
    fc = cfg.finetune
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = load_encoder(cfg, n_metrics, init, device, inputs, wide_spec)
    model = ChurnClassifier(enc, int(fc.head_hidden), float(fc.head_dropout), prior=float(tr.y.mean())).to(device)
    lr = float(fc.lr)
    # 预训练过的参数降低学习率；从零训练、以及没有预训练过的宽表 token 部分用正常学习率
    low = lr * float(fc.encoder_lr_mult) if init == "pretrained" else lr
    pretrained_params = [p for n, p in model.encoder.named_parameters() if not n.startswith("tok_wide.")]
    wide_params = [p for n, p in model.encoder.named_parameters() if n.startswith("tok_wide.")]
    wide_lr = low if (init == "pretrained" and (output_dir(cfg, "pretrain") / "encoder_joint.pt").exists()) else lr
    groups = [{"params": pretrained_params, "lr": low}, {"params": model.head.parameters(), "lr": lr}]
    if wide_params:
        groups.append({"params": wide_params, "lr": wide_lr})
    opt = torch.optim.AdamW(groups, weight_decay=float(fc.weight_decay))
    pw = fc.get("pos_weight")
    pos_weight = torch.tensor(float(pw), device=device) if pw else None
    Y = tr.y.astype(np.float32)
    bs = int(fc.batch_size)
    best, best_state, bad, hist = -np.inf, None, 0, []
    for epoch in range(int(fc.epochs)):
        model.train()
        tot, n = 0.0, 0
        for b in iter_batches(len(tr), bs, shuffle=True, rng=rng):
            batch = tr.batch(bb, b, device)
            y = torch.from_numpy(Y[b]).to(device)
            with autocast(cfg, device):
                logit = model(batch).float()
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(b)
            n += len(b)
        m = churn_metrics(va.y, predict(model, bb, va, bs * 2, cfg, device), cfg.eval.topk)
        hist.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val": m})
        log(f"    epoch {epoch} train_loss={tot / max(n, 1):.4f} val: {format_metrics(m, cfg.eval.topk)}")
        if m[fc.select_metric] > best:
            best, best_state, bad = m[fc.select_metric], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= int(fc.patience):
                break
    model.load_state_dict(best_state)
    return model, hist


def run_finetune(cfg, init: str = "pretrained", inputs=("wide", "seq"), tag: str | None = None) -> dict:
    inputs = parse_inputs(inputs)
    tag = tag or f"{cfg.model.type}_{'+'.join(inputs)}_{init}"
    set_seed(int(cfg.seed))
    device = get_device(cfg)
    tl = Timeline.from_config(cfg)
    split = TimeSplit.from_config(cfg, tl)
    store = SeqStore(seq_cache_dir(cfg), cfg)
    prep = fit_or_load_preprocessor(cfg, store, split)
    bb = BatchBuilder(store, prep, split.seq_len, device)
    out = output_dir(cfg, f"finetune_{tag}")
    df = label_samples(cfg, store, tl, split)
    parts = {s: Samples(df[df["split"] == s].reset_index(drop=True)) for s in ["train", "val", "test"]}
    wide_spec = None
    if "wide" in inputs:
        wide = load_wide_table(cfg, tl)
        wp = fit_or_load_wide_preprocessor(cfg, wide, parts["train"].df, output_dir(cfg, "pretrain") / "wide_preproc.json")
        wide_spec = wp.spec()
        for s in parts.values():
            s.num, s.cat = attach_wide(s.df, wide, wp)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    nF = len(store.metrics)
    bs = int(cfg.finetune.batch_size) * 2
    K = int(cfg.finetune.get("oof_folds") or 1)
    t0 = time.time()
    hists = []
    kw = dict(init=init, inputs=inputs, wide_spec=wide_spec, device=device)

    if K > 1:
        # 按用户分折：同一用户不同截止日的样本落在同一折
        rng = np.random.default_rng(int(cfg.seed))
        users = tr.df["uidx"].unique()
        fold_of = pd.Series(rng.permutation(len(users)) % K, index=users)
        fold = tr.df["uidx"].map(fold_of).to_numpy()
        tr_score = np.full(len(tr), np.nan)
        va_scores, te_scores = [], []
        for k in range(K):
            log(f"[{tag}] 第 {k + 1}/{K} 折：训练 {int((fold != k).sum())} 行，折外打分 {int((fold == k).sum())} 行")
            model, h = train_one(cfg, bb, nF, tr.take(np.nonzero(fold != k)[0]), va, seed=int(cfg.seed) + k, **kw)
            hists.append(h)
            tr_score[fold == k] = predict(model, bb, tr.take(np.nonzero(fold == k)[0]), bs, cfg, device)
            va_scores.append(predict(model, bb, va, bs, cfg, device))
            te_scores.append(predict(model, bb, te, bs, cfg, device))
            torch.save(model.state_dict(), out / f"model_fold{k}.pt")
        va_score, te_score = np.mean(va_scores, 0), np.mean(te_scores, 0)
    else:
        log(f"[{tag}] 训练（输入：{INPUT_NAMES[inputs]}，{'预训练初始化' if init == 'pretrained' else '从零训练'}）")
        model, h = train_one(cfg, bb, nF, tr, va, seed=int(cfg.seed), **kw)
        hists.append(h)
        tr_score, va_score, te_score = (predict(model, bb, s, bs, cfg, device) for s in (tr, va, te))
        torch.save(model.state_dict(), out / "model.pt")

    keep = ["split", "user_id", "cutoff_date", "cutoff", "label"]
    scores = pd.concat([tr.df[keep].assign(score=tr_score), va.df[keep].assign(score=va_score),
                        te.df[keep].assign(score=te_score)], ignore_index=True)
    scores["oof"] = K > 1
    scores.to_parquet(out / "scores.parquet", index=False)

    model_name = {"transformer": "Transformer", "gru": "GRU", "cnn": "CNN"}.get(cfg.model.type, cfg.model.type)
    kind = f"端到端 {model_name}" if inputs == ("wide", "seq") else model_name
    res = {"name": f"{kind}（{INPUT_NAMES[inputs]}，{'预训练初始化' if init == 'pretrained' else '从零训练'}）",
           "tag": tag, "inputs": list(inputs), "init": init, "folds": K, "seconds": round(time.time() - t0, 1)}
    for name, s, sc in [("val", va, va_score), ("test", te, te_score)]:
        res[name] = churn_metrics(s.y, sc, cfg.eval.topk)
        log(f"[{tag}] {name}: {format_metrics(res[name], cfg.eval.topk)}")
    if K > 1:
        res["train_oof"] = churn_metrics(tr.y, tr_score, cfg.eval.topk)
    save_json({**res, "history": hists}, output_dir(cfg, "metrics") / f"finetune_{tag}.json")
    return res
