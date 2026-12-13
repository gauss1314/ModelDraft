"""时间轴与时间切分（设计文档第 4 节）。

约定：
- 时间轴第 0 天是 data.start_date，共 data.num_days 天，日期用整数下标表示。
- 截止日 c：输入窗口是 [c-L, c-1]，标签窗口是 [c+gap, c+gap+W)。
- 预训练样本（截止日 c）用到 [c-L, c+H) 的数据，必须全部早于 pretrain_end。
"""

from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass, field

import numpy as np


def _to_date(x) -> dt.date:
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    return dt.date.fromisoformat(str(x)[:10])


@dataclass
class Timeline:
    start_date: dt.date
    num_days: int
    use_dow: bool = True  # 时间步不是"天"时（例如 data.time_unit: week）关闭星期几嵌入

    @classmethod
    def from_config(cls, cfg) -> "Timeline":
        unit = str(cfg.data.get("time_unit", "day"))
        return cls(_to_date(cfg.data.start_date), int(cfg.data.num_days), use_dow=(unit == "day"))

    def to_idx(self, d) -> int:
        return (_to_date(d) - self.start_date).days

    def to_date(self, i: int) -> dt.date:
        return self.start_date + dt.timedelta(days=int(i))

    def dates_to_idx(self, values) -> np.ndarray:
        """把一列日期（字符串、datetime64、date 均可）批量转成下标。"""
        arr = np.asarray(values).astype("datetime64[D]")
        return (arr - np.datetime64(self.start_date, "D")).astype(np.int64)

    def dow(self, idx: np.ndarray) -> np.ndarray:
        """星期几，0 = 周一。时间步不是天时全部返回 0（星期几嵌入退化为一个常数偏置）。"""
        if not self.use_dow:
            return np.zeros_like(np.asarray(idx))
        return (self.start_date.weekday() + np.asarray(idx)) % 7


@dataclass
class TimeSplit:
    seq_len: int
    label_gap: int
    label_window: int
    horizon: int
    train_cutoffs: list[int]
    val_cutoff: int
    test_cutoff: int
    pretrain_end: int
    pretrain_cutoffs: list[int] = field(default_factory=list)
    allow_label_overlap: bool = False

    @classmethod
    def from_config(cls, cfg, tl: Timeline) -> "TimeSplit":
        t = cfg.time
        pe = cfg.pretrain.get("end_date")
        split = cls(
            seq_len=int(t.seq_len),
            label_gap=int(t.get("label_gap", 0)),
            label_window=int(t.label_window),
            horizon=int(cfg.pretrain.forecast.horizon),
            train_cutoffs=[tl.to_idx(d) for d in t.train_cutoffs],
            val_cutoff=tl.to_idx(t.val_cutoff),
            test_cutoff=tl.to_idx(t.test_cutoff),
            pretrain_end=tl.to_idx(pe) if pe else tl.to_idx(t.val_cutoff),
            allow_label_overlap=bool(t.get("allow_label_overlap", False)),
        )
        stride = int(cfg.pretrain.cutoff_stride)
        last = split.pretrain_end - split.horizon
        split.pretrain_cutoffs = list(range(split.seq_len, last + 1, stride))
        split.validate(tl.num_days)
        return split

    def label_end(self, c: int) -> int:
        """标签窗口结束（不含）。"""
        return c + self.label_gap + self.label_window

    def validate(self, num_days: int) -> None:
        """按设计文档 4.2 节校验，不满足直接报错。"""
        errs = []
        L = self.seq_len
        # allow_label_overlap：提前很久预测（label_gap 大）时数据不够把各段标签窗口排开，
        # 只要求训练、验证的标签窗口在测试标签窗口开始前结束（不碰测试标签），允许越过验证/测试切点。
        test_label_start = self.test_cutoff + self.label_gap
        overlap = []
        for c in self.train_cutoffs:
            if c - L < 0:
                errs.append(f"训练切点 {c} 之前不足 {L} 天输入")
            if self.label_end(c) > self.val_cutoff:
                overlap.append(f"训练切点 {c} 的标签窗口结束于 {self.label_end(c)}，晚于验证切点 {self.val_cutoff}")
        if self.val_cutoff - L < 0:
            errs.append("验证切点之前不足一个输入窗口")
        if self.label_end(self.val_cutoff) > self.test_cutoff:
            overlap.append(f"验证标签窗口结束于 {self.label_end(self.val_cutoff)}，晚于测试切点 {self.test_cutoff}")
        if self.allow_label_overlap:
            for c in [*self.train_cutoffs, self.val_cutoff]:
                if self.label_end(c) > test_label_start:
                    errs.append(f"切点 {c} 的标签窗口结束于 {self.label_end(c)}，进入了测试标签窗口（从 {test_label_start} 开始）")
            if overlap:
                warnings.warn("allow_label_overlap：" + "；".join(overlap))
        else:
            errs.extend(overlap)
        if self.label_end(self.test_cutoff) > num_days:
            errs.append(f"测试标签窗口结束于 {self.label_end(self.test_cutoff)}，超出时间轴 {num_days} 天")
        if self.pretrain_end > self.test_cutoff:
            errs.append("pretrain.end_date 晚于测试切点，测试标签窗口会进入预训练数据")
        if not self.pretrain_cutoffs:
            errs.append("没有可用的预训练切点：检查 seq_len、horizon 和 pretrain.end_date")
        for c in self.pretrain_cutoffs:
            if c + self.horizon > self.pretrain_end:
                errs.append(f"预训练切点 {c} 的预测目标越过 pretrain_end")
        if errs:
            raise ValueError("时间切分校验失败：\n  - " + "\n  - ".join(errs))
        if self.pretrain_end > self.val_cutoff:
            warnings.warn("pretrain_end 晚于验证切点：验证集标签窗口会进入预训练，验证指标可能偏乐观")

    def describe(self, tl: Timeline) -> str:
        d = tl.to_date
        lines = [
            f"时间轴：{d(0)} ~ {d(tl.num_days - 1)}（{tl.num_days} 天）",
            f"输入窗口 {self.seq_len} 天，标签间隔 {self.label_gap} 天，标签窗口 {self.label_window} 天",
        ]
        for name, c in [*[("训练", c) for c in self.train_cutoffs], ("验证", self.val_cutoff), ("测试", self.test_cutoff)]:
            lines.append(
                f"  {name}切点 {d(c)}：输入 {d(c - self.seq_len)} ~ {d(c - 1)}，"
                f"标签 {d(c + self.label_gap)} ~ {d(self.label_end(c) - 1)}"
            )
        pc = self.pretrain_cutoffs
        lines.append(
            f"预训练：{len(pc)} 个切点（{d(pc[0])} ~ {d(pc[-1])}），未来 {self.horizon} 天汇总，"
            f"所有数据早于 {d(self.pretrain_end)}"
        )
        return "\n".join(lines)
