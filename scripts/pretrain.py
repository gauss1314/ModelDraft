"""自监督预训练：连续片段掩码重建 + 未来汇总预测。"""

from _common import config_from, parser

from churnseq.train.pretrain import run_pretrain

if __name__ == "__main__":
    run_pretrain(config_from(parser(__doc__).parse_args()))
