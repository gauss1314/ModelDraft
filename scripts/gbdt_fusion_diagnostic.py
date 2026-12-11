"""可选诊断：把纯序列模型的向量和折外分数加进 GBDT，判断序列里有没有宽表没有的信息。

这不是最终方案，见设计文档第 8 节。会依次：
1. 用交叉拟合（diagnostics.oof_folds 折）训练一个纯序列模型，得到训练集折外分数；
2. 如果还没导出过，导出阶段 A 预训练编码器的用户向量；
3. 跑三组 GBDT 融合实验。
"""

from _common import config_from, parser

from churnseq.config import output_dir
from churnseq.eval.fusion import run_fusion
from churnseq.eval.probe import extract_embeddings
from churnseq.train.finetune import run_finetune

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    args = p.parse_args()
    cfg = config_from(args)
    cfg.finetune.oof_folds = int(cfg.diagnostics.oof_folds)
    tag = f"diag_seq_oof_{args.init}"
    run_finetune(cfg, init=args.init, inputs="seq", tag=tag)
    if not (output_dir(cfg, "embeddings") / "pretrained.npz").exists():
        extract_embeddings(cfg, "pretrained")
    run_fusion(cfg, finetune_tag=tag)
