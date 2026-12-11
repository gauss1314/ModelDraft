"""GBDT 基线：只用宽表，作为端到端模型的比较对象。"""

from _common import config_from, parser

from churnseq.eval.gbdt import run_gbdt_baseline

if __name__ == "__main__":
    run_gbdt_baseline(config_from(parser(__doc__).parse_args()))
