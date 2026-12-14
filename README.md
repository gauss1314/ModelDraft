# ModelDraft：离网预测的端到端 Transformer（宽表 + 日级序列，自监督预训练）

用一个 Transformer 同时读**宽表字段**和**日级行为序列**，先在无标签数据上做自监督预训练，再用离网标签微调，目标是**单独**打败只用宽表的 GBDT。GBDT 只作对比基线。

- 设计文档：[docs/01_设计文档.md](docs/01_设计文档.md)（为什么这样做、时间切分防泄露、模型、预训练任务、评估口径、实验计划）
- 数据接口：[docs/02_数据接口说明.md](docs/02_数据接口说明.md)（三张输入表的格式、要替换的占位字段名、产物）
- 公开数据集验证：[docs/03_公开数据集验证.md](docs/03_公开数据集验证.md)（Yambda-50M、VK-LSVD 1%，类离网标签的定义和局限）
- 序列稠密化研究：[docs/04_序列稠密化研究.md](docs/04_序列稠密化研究.md)（原始数据有多稀疏，周/日/会话等几种序列构造在 Yambda-500M 上和 GBDT 的对比）
- 取数需求：[docs/05_取数需求.md](docs/05_取数需求.md)（交给数据团队的真实数据清单：表、字段、时间范围、离网口径、脱敏和交付要求）

代码是骨架：整个流程能在合成数据上从头跑到尾，接入真实数据只需要按数据接口准备三张表、改配置。

## 方案一句话

```
[CLS] + 宽表 token（每个字段或字段组一个，数值字段做分位数分段线性编码）
      + 日级 token（截止日前 112 天，每天一个，含缺失和星期几）
  → Transformer → 分类头
预训练：阶段 A 只用序列（连续片段掩码重建 + 预测未来 28 天汇总，多切点滑窗）
        阶段 B 宽表 + 序列联合（再加宽表字段掩码重建）
```

主实验是一组消融，全部在同一批样本、同一套时间切分上比较：

| 实验 | 命令 |
|---|---|
| GBDT 基线（只用宽表） | `scripts/gbdt_baseline.py` |
| **端到端 Transformer，预训练初始化（主模型）** | `scripts/finetune.py --inputs wide,seq --init pretrained` |
| 端到端 Transformer，随机初始化 | `scripts/finetune.py --inputs wide,seq --init scratch` |
| 纯序列 Transformer，预训练初始化 | `scripts/finetune.py --inputs seq --init pretrained` |
| 纯宽表 Transformer（复现现状） | `scripts/finetune.py --inputs wide --init scratch` |
| 线性探针（检查序列预训练学到了没有） | `scripts/linear_probe.py` |
| 可选诊断：把序列信息融合进 GBDT | `scripts/gbdt_fusion_diagnostic.py` |

融合诊断不是最终方案，只用来判断"序列里到底有没有宽表没有的信息"，见设计文档第 8 节。

## 安装

Python 3.10 及以上。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch 请按机器的 CUDA 版本从 [pytorch.org](https://pytorch.org) 选择安装命令；只用 CPU 跑合成数据也可以。

## 快速开始：合成数据

```bash
bash scripts/run_all.sh                      # 生成 2 万合成用户，跑完全部主实验，输出 outputs/synthetic/report.md
RUN_DIAGNOSTICS=1 bash scripts/run_all.sh    # 额外跑融合诊断
N_USERS=5000 bash scripts/run_all.sh         # 用户少一点，更快
```

4 核 CPU 上全流程约 21 分钟（含诊断）。冒烟测试（几百个用户，约半分钟）：`pytest -q tests/`。

## 公开数据集验证

```bash
python scripts/prepare_yambda.py  && bash scripts/run_all.sh configs/yambda50m.yaml
python scripts/prepare_yambda.py --size 500m && bash scripts/run_all.sh configs/yambda500m.yaml
python scripts/prepare_vklsvd.py  && bash scripts/run_all.sh configs/vklsvd_ur001.yaml
```

两个脚本会从 Hugging Face 下载公开文件、构造类离网标签、转成三张表并生成配置。详见 [docs/03_公开数据集验证.md](docs/03_公开数据集验证.md)。

结果（2026-12-11～12，CPU 小模型）：Yambda-500M（10 万用户）上 5 个随机种子里，端到端 Transformer 的前 5% 命中率每次都高于 GBDT，平均高 0.006～0.007（0.318～0.319 对 0.312），AUC 和 PR-AUC 也稳定地更好，但大部分提升纯宽表 Transformer 也能拿到；VK 上端到端（预训练）的 AUC 和 PR-AUC 稳定地更好，前 5% 命中率打平；Yambda-50M 样本太少，分不出高下。预训练在数据少时有帮助，数据多了作用变小（Yambda-500M 上和从零打平）。VK 和 Yambda-50M 只跑了一个随机种子。在 Yambda-500M 上换成更难的题（只看最近 7 天还活跃的用户，或提前 60 天预测）后，端到端对 GBDT 的前 5% 命中率优势反而缩到约 0.002，区间含 0。完整表格、bootstrap 区间和局限见 docs/03 第 6 节，原始指标在 `results/`。

## 分步运行

所有脚本都接受 `--config <配置>` 和 `--set key=value ...` 覆盖配置项，例如 `--set model.n_layers=2 pretrain.epochs=1`。

```bash
python scripts/check_config.py      --config configs/default.yaml   # 打印时间轴并校验防泄露规则
python scripts/build_sequences.py   --config configs/default.yaml   # 日级明细表 → 序列缓存（memmap）
python scripts/gbdt_baseline.py     --config configs/default.yaml
python scripts/pretrain.py          --config configs/default.yaml   # 阶段 A + 阶段 B
python scripts/linear_probe.py      --config configs/default.yaml
python scripts/finetune.py          --config configs/default.yaml --inputs wide,seq --init pretrained
python scripts/report.py            --config configs/default.yaml   # 汇总成 report.md
```

`run_all.sh` 也可以直接接真实配置：`bash scripts/run_all.sh configs/default.yaml`（配置文件名不含 `synthetic` 时不会生成合成数据）。

## 接入自己的数据

1. 按 [docs/02_数据接口说明.md](docs/02_数据接口说明.md) 准备三张表：日级明细表、宽表、标签表。建议先抽样 20 万用户。
2. 复制 `configs/default.yaml`，替换标了"占位"的内容：文件路径、列名、日级指标列表、宽表类别字段和字段分组正则、时间轴起止、训练/验证/测试切点。
3. `python scripts/check_config.py --config <你的配置>`，确认时间切分校验通过。
4. 先只跑 GBDT 基线，确认和线上现有模型的指标对得上，再跑其余实验。

`configs/default.yaml` 是为 GPU 准备的配置（d=128、4 层、混合精度）；`configs/synthetic_cpu.yaml` 是 CPU 演示用的小配置。

## 目录结构

```
configs/
  default.yaml            真实数据的配置模板（占位字段名需替换）
  synthetic_cpu.yaml      合成数据 + CPU 小模型
docs/
  01_设计文档.md
  02_数据接口说明.md
  03_公开数据集验证.md
results/                  公开数据集上的实验结果（report.md 和各实验指标）
scripts/                  每一步一个入口脚本，run_all.sh 串起来
src/churnseq/
  config.py utils.py
  data/
    timeline.py           时间轴、切点、防泄露校验
    synthetic.py          合成数据生成
    public.py             公开数据集（Yambda、VK-LSVD）转换和类离网标签
    build_cache.py        日级明细表 → memmap 序列缓存
    preprocess.py         日级指标标准化、分桶
    wide.py               宽表读取、分位数编码、字段分组
    batches.py            预训练样本、标签样本、组 batch、掩码与预测目标
  models/
    encoders.py           DayTokenizer、WideTokenizer、TabSeqTransformer，以及 GRU/CNN 对照
    heads.py              预训练头和分类头
  train/
    pretrain.py           阶段 A、阶段 B 预训练
    finetune.py           微调（可选按用户 K 折出折外分数）
  eval/
    metrics.py            AUC、PR-AUC、前 k% 命中率/召回率/提升度
    probe.py              线性探针
    gbdt.py               GBDT 基线
    fusion.py             可选的融合诊断
    report.py             汇总报告
tests/test_smoke.py       冒烟测试
```

## 产物

都在配置的 `paths.output_dir` 下：`metrics/` 里每个实验一个 JSON，`report.md` 是汇总表，`finetune_<实验名>/scores.parquet` 是每个样本的分数。详见数据接口说明第 5 节。

## 合成数据上的结果

`RUN_DIAGNOSTICS=1 bash scripts/run_all.sh`，2 万合成用户，4 核 CPU，测试集 15940 个样本、离网率 3.45%。完整表格在 `outputs/synthetic/report.md`。

| 实验 | AUC | PR-AUC | P@5% | P@5% 相对基线 |
|---|---|---|---|---|
| GBDT（宽表，基线） | 0.8258 | 0.4697 | 0.3438 | +0.0% |
| 端到端 Transformer（宽表+序列，预训练初始化） | 0.8298 | 0.4601 | 0.3375 | -1.8% |
| 端到端 Transformer（宽表+序列，从零训练） | 0.8321 | 0.4334 | 0.3312 | -3.6% |
| Transformer（纯序列，预训练初始化） | 0.8058 | 0.4362 | 0.3174 | -7.7% |
| Transformer（纯宽表，从零训练） | 0.8351 | 0.4511 | 0.3388 | -1.5% |
| 线性探针：预训练编码器 / 随机编码器 | 0.7085 / 0.6494 | 0.2368 / 0.1575 | 0.1895 / 0.1468 | |
| 融合诊断：GBDT + 纯序列模型折外分数 | 0.8285 | 0.4773 | 0.3413 | -0.7% |

怎么看：

- **这组数字只证明代码能跑通，不说明真实数据上的效果。** 合成数据的离网信号大多在周粒度上就能看出来（宽表已经汇总了），所以序列没有多少宽表之外的信息，各模型基本持平是预期内的。
- 序列预训练学到了东西：冻结的预训练编码器做线性探针，明显好于随机编码器（P@5% 0.19 对 0.15）；端到端模型在预训练初始化下 PR-AUC 比从零训练高（0.460 对 0.433）。
- 端到端模型没有超过纯宽表 Transformer，融合诊断也显示序列对 GBDT 没有增益，两者一致指向"合成数据的序列里没有新信息"，按设计文档第 2 节，这种情况下该加新数据源，而不是继续调模型。真实数据上要重新看这几行。
- CPU 演示配置很小（2 层、64 维、每阶段 2 个 epoch），真实数据请用 `configs/default.yaml` 并在 GPU 上跑。
