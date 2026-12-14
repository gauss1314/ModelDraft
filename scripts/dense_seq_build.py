"""从 Yambda 原始事件为每个标签样本构造几种稠密序列表示（见 docs/04_序列稠密化研究.md）。

用法：python scripts/dense_seq_build.py --config configs/yambda500m.yaml \
          [--raw-file data/raw/yambda/flat/500m/multi_event.parquet] [--out data/yambda500m/dense_seq]
样本和主流程完全一致：标签表 ∩ 宽表，只取训练/验证/测试切点。
"""

from pathlib import Path

import numpy as np
import pandas as pd

from _common import ROOT, config_from, parser

from churnseq.data.timeline import TimeSplit, Timeline
from churnseq.data.wide import load_wide_table
from churnseq.research.dense_seq import build
from churnseq.utils import log


def main():
    p = parser(__doc__)
    p.add_argument("--raw-file", default=str(ROOT / "data/raw/yambda/flat/500m/multi_event.parquet"))
    p.add_argument("--out", default=None, help="默认 <daily 所在目录>/dense_seq")
    a = p.parse_args()
    cfg = config_from(a)
    tl = Timeline.from_config(cfg)
    split = TimeSplit.from_config(cfg, tl)
    out = Path(a.out or Path(cfg.paths.daily).parent / "dense_seq")
    cols = cfg.data.columns
    lab = pd.read_parquet(cfg.paths.labels).rename(columns={cols.user_id: "user_id", cols.cutoff: "cutoff_date",
                                                            cols.label: "label"})
    lab["user_id"] = lab["user_id"].astype(str)
    lab["cutoff"] = tl.dates_to_idx(pd.to_datetime(lab["cutoff_date"]).to_numpy())
    name = {c: "train" for c in split.train_cutoffs}
    name[split.val_cutoff] = "val"
    name[split.test_cutoff] = "test"
    lab["split"] = lab["cutoff"].map(name)
    lab = lab[lab["split"].notna()]
    wide = load_wide_table(cfg, tl)[["user_id", "cutoff"]]
    s = lab.merge(wide, on=["user_id", "cutoff"], how="inner")
    s["uid"] = s["user_id"].astype(np.int64)
    s = s.sort_values(["uid", "cutoff"]).reset_index(drop=True)[["user_id", "uid", "cutoff", "split", "label"]]
    out.mkdir(parents=True, exist_ok=True)
    s.to_parquet(out / "samples.parquet", index=False)
    for k in ["train", "val", "test"]:
        part = s[s["split"] == k]
        log(f"{k}: {len(part)} 个样本，类离网率 {part['label'].mean():.4f}")
    cuts = sorted(set(split.train_cutoffs) | {split.val_cutoff, split.test_cutoff})
    build(Path(a.raw_file), s, cuts, tl.num_days, out)


if __name__ == "__main__":
    main()
