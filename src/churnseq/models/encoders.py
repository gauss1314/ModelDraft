"""编码器（设计文档第 5 节）。

主模型 TabSeqTransformer：一个 Transformer 同时读宽表字段和日级序列。
    token 序列 = [CLS] + 宽表字段 token（每个字段一个） + 日级 token（每天一个）
    inputs 可以是 ("wide", "seq")、("seq",)、("wide",)，后两者用于消融。

对照编码器 GRU / CNN 只读日级序列。

所有编码器的接口一致：
    day_states, user_vec, wide_states = encoder(batch, mask=None, wide_mask=None)
    day_states:  [B, L, d] 或 None      每天的输出，用于日级掩码重建
    user_vec:    [B, out_dim]           池化后的用户向量，用于未来汇总预测、分类、导出
    wide_states: [B, N_wide, d] 或 None 每个宽表字段的输出，用于字段掩码重建
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """按权重 w [B, L] 对 h [B, L, d] 求平均，全为 0 时返回 0。"""
    w = w.float().unsqueeze(-1)
    return (h * w).sum(1) / w.sum(1).clamp(min=1.0)


def piecewise_linear(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """分段线性编码：x [B, N]，edges [N, T+1] -> [B, N, T]，第 t 维表示 x 在第 t 个分位区间里走了多少。"""
    lo, hi = edges[:, :-1], edges[:, 1:]
    width = (hi - lo).clamp(min=1e-6)
    return ((x.unsqueeze(-1) - lo) / width).clamp(0.0, 1.0)


class DayTokenizer(nn.Module):
    """每天一个 token = 数值投影（含"是否为 0"标志）+ 星期几嵌入 + 位置嵌入；缺失天、掩码天用可学习向量替换。"""

    def __init__(self, n_metrics: int, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.value_proj = nn.Linear(2 * n_metrics, d_model)
        self.dow_emb = nn.Embedding(7, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)  # 位置 i 等价于"距截止日 L-i 天"
        self.missing_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.mask_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, batch: dict, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.value_proj(torch.cat([batch["x"], batch["zero"]], -1))
        h = torch.where(batch["obs"].unsqueeze(-1), h, self.missing_emb.to(h.dtype))
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_emb.to(h.dtype), h)
        h = h + self.dow_emb(batch["dow"]) + self.pos_emb(torch.arange(h.shape[1], device=h.device))
        return self.drop(self.norm(h))


class WideTokenizer(nn.Module):
    """宽表字段 -> token。

    数值字段：分段线性编码后，每个字段有自己的线性层（FT-Transformer 的做法），再加字段自己的偏置；
    空值换成该字段专属的 [MISSING] 向量。类别字段：字段专属的嵌入表 + 字段偏置。
    默认每个字段一个 token；配置了字段分组时，同组字段的向量相加成一个 token（例如同一指标的 16 周），
    几百个字段时可以大幅减少 token 数。
    """

    def __init__(self, spec: dict, d_model: int, dropout: float):
        super().__init__()
        n_num, n_bins, cards = spec["n_num"], spec["n_bins"], spec["cat_cards"]
        self.n_num, self.n_cat = n_num, len(cards)
        self.register_buffer("edges", torch.tensor(spec["edges"], dtype=torch.float32).reshape(n_num, n_bins + 1))
        self.num_w = nn.Parameter(torch.randn(n_num, n_bins, d_model) * (1.0 / n_bins ** 0.5))
        self.num_b = nn.Parameter(torch.randn(n_num, d_model) * 0.02)
        self.num_missing = nn.Parameter(torch.randn(n_num, d_model) * 0.02)
        if cards:
            self.register_buffer("cat_offsets", torch.tensor([0] + list(cards[:-1])).cumsum(0))
            self.cat_emb = nn.Embedding(sum(cards), d_model)
            self.cat_b = nn.Parameter(torch.randn(len(cards), d_model) * 0.02)
        gids = spec.get("group_ids") or list(range(n_num + len(cards)))
        self.n_groups = int(spec.get("n_groups") or len(gids))
        self.register_buffer("group_ids", torch.tensor(gids, dtype=torch.long))
        self.group_b = nn.Parameter(torch.randn(self.n_groups, d_model) * 0.02)
        self.field_query = nn.Parameter(torch.randn(n_num, d_model) * 0.02)  # 字段掩码重建时区分组内字段
        self.mask_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    @property
    def n_tokens(self) -> int:
        return self.n_groups

    def num_bins(self, num: torch.Tensor) -> torch.Tensor:
        """数值字段所在的分位桶 [B, n_num]，用作字段掩码重建的目标。"""
        inner = self.edges[:, 1:-1]
        out = (num.unsqueeze(-1) >= inner.unsqueeze(0)).sum(-1)
        return out.long()

    def forward(self, num: torch.Tensor, cat: torch.Tensor, field_mask: torch.Tensor | None = None):
        parts = []
        if self.n_num:
            isnan = torch.isnan(num)
            enc = piecewise_linear(torch.nan_to_num(num), self.edges)
            h = torch.einsum("bnt,ntd->bnd", enc, self.num_w) + self.num_b
            parts.append(torch.where(isnan.unsqueeze(-1), self.num_missing.to(h.dtype), h))
        if self.n_cat:
            parts.append(self.cat_emb(cat + self.cat_offsets) + self.cat_b)
        h = torch.cat(parts, 1)                                   # [B, 字段数, d]
        g = h.new_zeros(h.shape[0], self.n_groups, h.shape[2]).index_add_(1, self.group_ids, h)
        h = g + self.group_b                                      # [B, token 数, d]
        if field_mask is not None:  # field_mask 是 token 级别的 [B, token 数]
            h = torch.where(field_mask.unsqueeze(-1), self.mask_emb.to(h.dtype), h)
        return self.drop(self.norm(h))


class TabSeqTransformer(nn.Module):
    def __init__(self, n_metrics, seq_len, d_model=128, n_layers=4, n_heads=4, ff_mult=4,
                 dropout=0.1, pooling="cls_mean", use_seq=True, wide_spec=None):
        super().__init__()
        assert pooling in ("cls", "mean", "cls_mean")
        assert use_seq or wide_spec is not None, "至少要有一种输入"
        self.pooling, self.use_seq = pooling, use_seq
        self.tok_day = DayTokenizer(n_metrics, d_model, seq_len, dropout) if use_seq else None
        self.tok_wide = WideTokenizer(wide_spec, d_model, dropout) if wide_spec is not None else None
        self.cls_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.seg_emb = nn.Embedding(2, d_model)  # 0 = 宽表字段，1 = 日级 token
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_mult * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.out_dim = 2 * d_model if pooling == "cls_mean" else d_model

    def forward(self, batch, mask=None, wide_mask=None):
        B = batch["obs"].shape[0] if "obs" in batch else batch["wide_num"].shape[0]
        parts = [self.cls_emb.expand(B, 1, -1)]
        n_w = 0
        if self.tok_wide is not None:
            w = self.tok_wide(batch["wide_num"], batch["wide_cat"], wide_mask) + self.seg_emb.weight[0]
            n_w = w.shape[1]
            parts.append(w)
        if self.use_seq:
            parts.append(self.tok_day(batch, mask) + self.seg_emb.weight[1])
        h = self.final_norm(self.encoder(torch.cat(parts, 1)))
        cls = h[:, 0]
        wide_states = h[:, 1:1 + n_w] if n_w else None
        day_states = h[:, 1 + n_w:] if self.use_seq else None
        if self.use_seq:
            mean = masked_mean(day_states, _pool_weight(batch, mask))
        else:
            mean = wide_states.mean(1)
        vec = {"cls": cls, "mean": mean}.get(self.pooling)
        if vec is None:
            vec = torch.cat([cls, mean], -1)
        return day_states, vec, wide_states


def _pool_weight(batch: dict, mask):
    w = batch["obs"]
    if mask is not None:
        w = w & ~mask
    return w


class GRUSeqEncoder(nn.Module):
    """对照：双向 GRU，只读日级序列，池化为平均 + 两个方向的末状态。"""

    def __init__(self, n_metrics, seq_len, d_model=128, n_layers=2, dropout=0.1, **_):
        super().__init__()
        self.tok_day = DayTokenizer(n_metrics, d_model, seq_len, dropout)
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=n_layers, batch_first=True,
                          bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.d_model = d_model
        self.out_dim = 2 * d_model

    def forward(self, batch, mask=None, wide_mask=None):
        states, h_n = self.gru(self.tok_day(batch, mask))
        last = torch.cat([h_n[-2], h_n[-1]], -1)
        return states, torch.cat([masked_mean(states, _pool_weight(batch, mask)), last], -1), None


class ConvBlock(nn.Module):
    def __init__(self, d, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):  # [B, L, d]
        y = self.conv(self.norm(h).transpose(1, 2)).transpose(1, 2)
        return h + self.drop(F.gelu(y))


class CNNSeqEncoder(nn.Module):
    """对照：残差空洞一维卷积，只读日级序列，池化为平均 + 最大。"""

    def __init__(self, n_metrics, seq_len, d_model=128, n_layers=4, dropout=0.1, **_):
        super().__init__()
        self.tok_day = DayTokenizer(n_metrics, d_model, seq_len, dropout)
        self.blocks = nn.ModuleList([ConvBlock(d_model, 2 ** (i % 4), dropout) for i in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.out_dim = 2 * d_model

    def forward(self, batch, mask=None, wide_mask=None):
        h = self.tok_day(batch, mask)
        for b in self.blocks:
            h = b(h)
        states = self.final_norm(h)
        w = _pool_weight(batch, mask)
        mx = states.masked_fill(~w.unsqueeze(-1), -1e4).max(1).values
        mx = torch.where(w.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return states, torch.cat([masked_mean(states, w), mx], -1), None


def build_encoder(cfg, n_metrics: int, inputs=("wide", "seq"), wide_spec: dict | None = None) -> nn.Module:
    """inputs 决定读哪些输入；读宽表时必须给 wide_spec（来自 WidePreprocessor.spec() 并带上 edges）。"""
    m = cfg.model
    inputs = tuple(inputs)
    kw = dict(n_metrics=n_metrics, seq_len=int(cfg.time.seq_len), d_model=int(m.d_model),
              n_layers=int(m.n_layers), dropout=float(m.dropout))
    if m.type == "transformer":
        return TabSeqTransformer(n_heads=int(m.n_heads), ff_mult=int(m.ff_mult), pooling=m.pooling,
                                 use_seq="seq" in inputs,
                                 wide_spec=wide_spec if "wide" in inputs else None, **kw)
    if "wide" in inputs:
        raise ValueError("读宽表的端到端模型只支持 model.type=transformer；GRU/CNN 只用于纯序列对照")
    if m.type == "gru":
        return GRUSeqEncoder(**kw)
    if m.type == "cnn":
        return CNNSeqEncoder(**kw)
    raise ValueError(f"未知的 model.type：{m.type}")


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
