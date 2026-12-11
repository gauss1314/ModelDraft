"""生成合成数据（三张表），格式与 docs/02_数据接口说明.md 一致。"""

from pathlib import Path

from _common import config_from, parser

from churnseq.data.synthetic import make_synthetic
from churnseq.data.timeline import TimeSplit, Timeline
from churnseq.utils import log

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--n-users", type=int, default=20000)
    args = p.parse_args()
    cfg = config_from(args)
    tl = Timeline.from_config(cfg)
    split = TimeSplit.from_config(cfg, tl)
    cutoffs = split.train_cutoffs + [split.val_cutoff, split.test_cutoff]
    daily, wide, labels, truth = make_synthetic(args.n_users, tl, cutoffs, split.label_gap,
                                                split.label_window, seed=int(cfg.seed))
    for key, df in [("daily", daily), ("wide", wide), ("labels", labels)]:
        path = Path(cfg.paths[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        log(f"{key}: {df.shape} -> {path}")
    truth.to_parquet(Path(cfg.paths.labels).parent / "truth.parquet", index=False)
    log("各切点离网率：\n" + labels.groupby("cutoff_date")["churn"].agg(["size", "mean"]).to_string())
