"""打印时间轴并按设计文档第 4 节校验时间切分。"""

from _common import config_from, parser

from churnseq.data.timeline import TimeSplit, Timeline

if __name__ == "__main__":
    cfg = config_from(parser(__doc__).parse_args())
    tl = Timeline.from_config(cfg)
    print(TimeSplit.from_config(cfg, tl).describe(tl))
    print("时间切分校验通过。")
