"""预训练头、分类头，以及把编码器和头组合起来的模型（设计文档 6、7 节）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))


class PretrainModel(nn.Module):
    """编码器 + 日级掩码重建头 + 宽表字段掩码重建头 + 未来汇总头。"""

    def __init__(self, encoder: nn.Module, n_metrics: int, n_bins: int, n_reg: int, n_bin_targets: int,
                 wide_bins: int = 0):
        super().__init__()
        self.encoder = encoder
        self.n_metrics, self.n_bins = n_metrics, n_bins
        d = encoder.d_model
        self.recon_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_metrics * n_bins))
        self.wide_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, wide_bins)) if wide_bins else None
        self.n_reg, self.n_bin_targets = n_reg, n_bin_targets
        self.forecast_head = mlp(encoder.out_dim, encoder.out_dim, n_reg + n_bin_targets, 0.1)

    def mask_losses(self, batch: dict, mask: torch.Tensor | None, bins: torch.Tensor | None,
                    wide_mask: torch.Tensor | None = None) -> dict:
        """一次前向同时算两种掩码重建：
        - 日级：只在"被遮住且当天有记录"的位置上，每个指标一个 K 类交叉熵；
        - 宽表：被遮住的 token 里每个非空数值字段，预测字段值所在的分位桶。
        """
        day_states, _, wide_states = self.encoder(batch, mask, wide_mask)
        out = {}
        if mask is not None:
            sel = mask & batch["obs"]
            if sel.any():
                logits = self.recon_head(day_states[sel]).view(-1, self.n_metrics, self.n_bins)
                out["mask"] = F.cross_entropy(logits.reshape(-1, self.n_bins), bins[sel].reshape(-1))
            else:
                out["mask"] = day_states.sum() * 0.0
        if wide_mask is not None and self.wide_head is not None:
            tok = self.encoder.tok_wide
            num = batch["wide_num"]
            gid = tok.group_ids[:tok.n_num]                      # 每个数值字段所在的 token
            sel = wide_mask[:, gid] & ~torch.isnan(num)           # 被遮住的 token 里的非空数值字段
            if sel.any():
                target = tok.num_bins(torch.nan_to_num(num))[sel]
                q = wide_states[:, gid] + tok.field_query          # 组 token 的输出 + 字段查询向量
                out["wide_mask"] = F.cross_entropy(self.wide_head(q[sel]), target)
            else:
                out["wide_mask"] = wide_states.sum() * 0.0
        return out

    def forecast_loss(self, batch: dict, targets: dict) -> torch.Tensor:
        _, vec, _ = self.encoder(batch)
        out = self.forecast_head(vec)
        loss = F.smooth_l1_loss(out[:, :self.n_reg], targets["reg"])
        if self.n_bin_targets:
            loss = loss + F.binary_cross_entropy_with_logits(out[:, self.n_reg:], targets["bin"])
        return loss


class ChurnClassifier(nn.Module):
    """编码器 + 两层 MLP 分类头。"""

    def __init__(self, encoder: nn.Module, hidden: int, dropout: float, prior: float | None = None):
        super().__init__()
        self.encoder = encoder
        self.head = mlp(encoder.out_dim, hidden, 1, dropout)
        if prior is not None and 0 < prior < 1:
            # 输出偏置初始化为整体离网率的 logit，避免不平衡数据上前几百步都在学偏置
            nn.init.constant_(self.head[-1].bias, float(torch.logit(torch.tensor(prior))))

    def forward(self, batch: dict) -> torch.Tensor:
        _, vec, _ = self.encoder(batch)
        return self.head(vec).squeeze(-1)
