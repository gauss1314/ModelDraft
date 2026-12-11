"""自监督预训练（设计文档第 6 节），分两个阶段，都不用标签：

阶段 A（序列预训练）：只读日级序列，多切点滑窗，样本量大。
    任务：连续片段掩码重建 + 未来汇总预测。产物 pretrain/encoder.pt。
阶段 B（联合预训练，可选）：宽表字段 + 日级序列一起读，在 pretrain_end 之前的宽表快照上训练。
    从阶段 A 的权重继续，任务：日级掩码 + 宽表字段掩码 + 未来汇总预测。产物 pretrain/encoder_joint.pt。
端到端模型微调时优先加载阶段 B 的权重。
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch

from ..config import dump_config, output_dir, seq_cache_dir
from ..data.batches import BatchBuilder, iter_batches, pretrain_samples
from ..data.build_cache import SeqStore
from ..data.preprocess import Preprocessor
from ..data.timeline import TimeSplit, Timeline
from ..data.wide import KEYS, attach_wide, fit_or_load_wide_preprocessor, load_wide_table, wide_tensors
from ..models.encoders import build_encoder, count_params
from ..models.heads import PretrainModel
from ..utils import get_device, log, save_json, set_seed


def autocast(cfg, device):
    if device.type == "cuda" and cfg.train.get("amp"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def cosine_schedule(opt, total_steps: int, warmup_frac: float):
    warm = max(1, int(total_steps * warmup_frac))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def fit_or_load_preprocessor(cfg, store: SeqStore, split: TimeSplit, refit: bool = False) -> Preprocessor:
    path = output_dir(cfg, "pretrain") / "preproc.json"
    if path.exists() and not refit:
        return Preprocessor.load(path)
    prep = Preprocessor.fit(store, split.pretrain_end, int(cfg.pretrain.mask.n_bins), seed=int(cfg.seed))
    prep.save(path)
    log(f"预处理统计量已保存：{path}")
    return prep


def wide_fit_rows(wide: pd.DataFrame, split: TimeSplit) -> pd.DataFrame:
    """可用于拟合宽表预处理和联合预训练的快照：截止日 + H 不晚于 pretrain_end，且前面有完整输入窗口。"""
    ok = (wide["cutoff"] + split.horizon <= split.pretrain_end) & (wide["cutoff"] >= split.seq_len)
    return wide.loc[ok, KEYS].reset_index(drop=True)


def _split_holdout(U, rng, frac):
    users = np.unique(U)
    hold = rng.choice(users, max(1, int(len(users) * frac)), replace=False)
    return np.isin(U, hold)  # 按用户留出，同一用户的所有样本都在留出集里


def _train_phase(name, cfg, model, bb, rng, device, U, C, wide_arrays, epochs, max_per_epoch,
                 weights: dict, field_mask_ratio: float, split, zero_idx, pos_idx):
    pc = cfg.pretrain
    is_hold = _split_holdout(U, rng, float(pc.holdout_frac))
    tr_idx, va_idx = np.nonzero(~is_hold)[0], np.nonzero(is_hold)[0]
    if len(va_idx) > 20000:
        va_idx = rng.choice(va_idx, 20000, replace=False)
    bs = int(pc.batch_size)
    per_epoch = min(len(tr_idx), int(max_per_epoch or len(tr_idx)))
    total = math.ceil(per_epoch / bs) * int(epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=float(pc.lr), weight_decay=float(pc.weight_decay))
    sched = cosine_schedule(opt, total, float(pc.warmup_frac))

    def losses_for(idx):
        batch = bb.inputs(U[idx], C[idx])
        if wide_arrays is not None:
            batch.update(wide_tensors(wide_arrays[0][idx], wide_arrays[1][idx], device))
        out = {}
        with autocast(cfg, device):
            mask = bins = wmask = None
            if weights.get("mask", 0) > 0:
                mask = bb.span_mask(batch["obs"], float(pc.mask.ratio), int(pc.mask.span_min),
                                    int(pc.mask.span_max), rng)
                bins = Preprocessor.to_bins(batch["x_log"], bb.edges)
            if wide_arrays is not None and weights.get("wide_mask", 0) > 0:
                n_tok = model.encoder.tok_wide.n_tokens
                wmask = torch.from_numpy(rng.random((len(idx), n_tok)) < field_mask_ratio).to(device)
            if mask is not None or wmask is not None:
                out.update(model.mask_losses(batch, mask, bins, wmask))
            if weights.get("forecast", 0) > 0:
                tg = bb.forecast_targets(U[idx], C[idx], split.horizon, zero_idx, pos_idx)
                out["forecast"] = model.forecast_loss(batch, tg)
        total_loss = sum(weights.get(k, 0.0) * v for k, v in out.items())
        return total_loss, {k: float(v.detach()) for k, v in out.items()}

    history, step, t0 = [], 0, time.time()
    for epoch in range(int(epochs)):
        model.train()
        order = rng.permutation(tr_idx)[:per_epoch]
        ema = {}
        for b in iter_batches(len(order), bs, shuffle=False):
            loss, parts = losses_for(order[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(pc.grad_clip))
            opt.step()
            sched.step()
            step += 1
            for k, v in parts.items():
                ema[k] = 0.98 * ema[k] + 0.02 * v if k in ema else v
            if step % int(pc.log_every) == 0:
                log(f"[{name}] epoch {epoch} step {step}/{total} " + " ".join(f"{k}={v:.4f}" for k, v in ema.items())
                    + f" lr={sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.3f}s/step")
        model.eval()
        agg, n = {}, 0
        with torch.no_grad():
            for b in iter_batches(len(va_idx), bs * 2, shuffle=False):
                _, parts = losses_for(va_idx[b])
                for k, v in parts.items():
                    agg[k] = agg.get(k, 0.0) + v * len(b)
                n += len(b)
        val = {k: v / max(n, 1) for k, v in agg.items()}
        history.append({"epoch": epoch, "val": val, "train_ema": dict(ema)})
        log(f"[{name}] epoch {epoch} 留出用户验证损失：" + " ".join(f"{k}={v:.4f}" for k, v in val.items()))
    return {"n_train": int(len(tr_idx)), "n_holdout": int(len(va_idx)), "steps": step,
            "seconds": round(time.time() - t0, 1), "history": history}


def run_pretrain(cfg) -> dict:
    set_seed(int(cfg.seed))
    device = get_device(cfg)
    tl = Timeline.from_config(cfg)
    split = TimeSplit.from_config(cfg, tl)
    log("\n" + split.describe(tl))
    store = SeqStore(seq_cache_dir(cfg), cfg)
    out = output_dir(cfg, "pretrain")
    dump_config(cfg, out / "config.yaml")
    prep = fit_or_load_preprocessor(cfg, store, split, refit=True)
    bb = BatchBuilder(store, prep, split.seq_len, device)
    rng = np.random.default_rng(int(cfg.seed))

    pc = cfg.pretrain
    metrics = list(store.metrics)
    zero_idx = [metrics.index(m) for m in pc.forecast.get("zero_metrics", [])]
    pos_idx = [metrics.index(m) for m in pc.forecast.get("positive_metrics", [])]
    nF = len(metrics)
    head_kw = dict(n_metrics=nF, n_bins=int(pc.mask.n_bins), n_reg=nF + 1, n_bin_targets=len(zero_idx) + len(pos_idx))
    common = dict(cfg=cfg, bb=bb, rng=rng, device=device, split=split, zero_idx=zero_idx, pos_idx=pos_idx)
    summary = {}

    # ---------------- 阶段 A：序列预训练 ----------------
    U, C = pretrain_samples(store, split, int(pc.min_observed_days), pc.get("max_users"), int(cfg.seed))
    enc = build_encoder(cfg, nF, inputs=("seq",))
    model = PretrainModel(enc, **head_kw).to(device)
    log(f"[阶段A] 编码器 {cfg.model.type}，参数量 {count_params(enc) / 1e6:.2f}M")
    summary["phase_a"] = _train_phase("阶段A", model=model, U=U, C=C, wide_arrays=None, epochs=int(pc.epochs),
                                      max_per_epoch=pc.get("max_samples_per_epoch"), weights=dict(pc.tasks),
                                      field_mask_ratio=0.0, **common)
    torch.save({"encoder": enc.state_dict(), "model_cfg": dict(cfg.model), "inputs": ["seq"],
                "metrics": metrics, "seq_len": split.seq_len}, out / "encoder.pt")
    log(f"[阶段A] 编码器已保存：{out / 'encoder.pt'}")

    # ---------------- 阶段 B：宽表 + 序列联合预训练 ----------------
    jc = pc.get("joint") or {}
    if int(jc.get("epochs", 0)) > 0 and cfg.model.type == "transformer":
        wide = load_wide_table(cfg, tl)
        rows = wide_fit_rows(wide, split)
        rows["uidx"] = store.user_index(rows["user_id"].to_numpy())
        rows = rows[rows["uidx"] >= 0].reset_index(drop=True)
        wp = fit_or_load_wide_preprocessor(cfg, wide, rows, out / "wide_preproc.json", refit=True)
        num, cat = attach_wide(rows, wide, wp)
        dates = sorted({str(tl.to_date(c)) for c in rows["cutoff"].unique()})
        log(f"[阶段B] 联合预训练快照 {len(rows)} 行，截止日 {dates}")
        jenc = build_encoder(cfg, nF, inputs=("wide", "seq"), wide_spec=wp.spec())
        missing, unexpected = jenc.load_state_dict(enc.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("tok_wide.") for k in missing), (missing, unexpected)
        jmodel = PretrainModel(jenc, **head_kw, wide_bins=wp.n_bins).to(device)
        jmodel.recon_head.load_state_dict(model.recon_head.state_dict())
        jmodel.forecast_head.load_state_dict(model.forecast_head.state_dict())
        log(f"[阶段B] 编码器参数量 {count_params(jenc) / 1e6:.2f}M，"
            f"token 数 {1 + jenc.tok_wide.n_tokens + split.seq_len}")
        summary["phase_b"] = _train_phase(
            "阶段B", model=jmodel, U=rows["uidx"].to_numpy(), C=rows["cutoff"].to_numpy(), wide_arrays=(num, cat),
            epochs=int(jc.epochs), max_per_epoch=jc.get("max_samples_per_epoch"), weights=dict(jc.tasks),
            field_mask_ratio=float(jc.field_mask_ratio), **common)
        torch.save({"encoder": jenc.state_dict(), "model_cfg": dict(cfg.model), "inputs": ["wide", "seq"],
                    "metrics": metrics, "seq_len": split.seq_len}, out / "encoder_joint.pt")
        log(f"[阶段B] 编码器已保存：{out / 'encoder_joint.pt'}")
    summary["encoder_params"] = count_params(enc)
    save_json(summary, out / "pretrain_log.json")
    return summary
