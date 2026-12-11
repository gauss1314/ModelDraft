"""汇总所有实验的测试集指标，写到 <output_dir>/report.md。"""

from _common import config_from, parser

from churnseq.eval.report import build_report

if __name__ == "__main__":
    print(build_report(config_from(parser(__doc__).parse_args())))
