"""离网标签微调。

--inputs wide,seq   端到端：宽表字段 + 日级序列（主实验，默认）
--inputs seq        纯序列（消融）
--inputs wide       只读宽表的 Transformer（消融，对应"宽表上 Transformer 不如 GBDT"的现状）
--init pretrained   加载预训练权重（默认）；--init scratch 从零训练
"""

from _common import config_from, parser

from churnseq.train.finetune import run_finetune

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--inputs", default="wide,seq", help="wide,seq | seq | wide")
    p.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    p.add_argument("--tag", default=None, help="实验名，默认 <model.type>_<inputs>_<init>")
    args = p.parse_args()
    run_finetune(config_from(args), init=args.init, inputs=args.inputs, tag=args.tag)
