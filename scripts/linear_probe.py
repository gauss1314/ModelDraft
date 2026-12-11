"""导出用户向量并做线性探针：预训练编码器 vs. 随机初始化编码器。"""

from _common import config_from, parser

from churnseq.eval.probe import extract_embeddings, run_probe

if __name__ == "__main__":
    cfg = config_from(parser(__doc__).parse_args())
    for which in ["pretrained", "random"]:
        extract_embeddings(cfg, which)
        run_probe(cfg, which)
