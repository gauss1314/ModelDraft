#!/usr/bin/env bash
# 端到端跑通全流程。用法：
#   bash scripts/run_all.sh                         # 合成数据 + CPU 小模型
#   bash scripts/run_all.sh configs/default.yaml    # 自己的数据（跳过合成数据生成）
#   RUN_DIAGNOSTICS=1 bash scripts/run_all.sh       # 额外跑可选的 GBDT 融合诊断
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/synthetic_cpu.yaml}"
PY="${PYTHON:-python}"

# 1. 准备数据
"$PY" scripts/check_config.py --config "$CONFIG"
if [[ "$CONFIG" == *synthetic* ]]; then
  "$PY" scripts/make_synthetic_data.py --config "$CONFIG" --n-users "${N_USERS:-20000}"
fi
"$PY" scripts/build_sequences.py --config "$CONFIG"

# 2. 基线
"$PY" scripts/gbdt_baseline.py --config "$CONFIG"

# 3. 预训练（阶段 A 序列 + 阶段 B 宽表与序列联合），并用线性探针检查阶段 A
"$PY" scripts/pretrain.py     --config "$CONFIG"
"$PY" scripts/linear_probe.py --config "$CONFIG"

# 4. 主实验：端到端 Transformer（宽表 + 序列），以及消融
"$PY" scripts/finetune.py --config "$CONFIG" --inputs wide,seq --init pretrained
"$PY" scripts/finetune.py --config "$CONFIG" --inputs wide,seq --init scratch
"$PY" scripts/finetune.py --config "$CONFIG" --inputs seq      --init pretrained
"$PY" scripts/finetune.py --config "$CONFIG" --inputs wide     --init scratch

# 5. 测试集上与 GBDT 的配对 bootstrap 比较（P@5% 等差值的 95% 区间）
"$PY" scripts/compare_bootstrap.py --config "$CONFIG"

# 6. 可选诊断
if [[ "${RUN_DIAGNOSTICS:-0}" == "1" ]]; then
  "$PY" scripts/gbdt_fusion_diagnostic.py --config "$CONFIG"
fi

"$PY" scripts/report.py --config "$CONFIG"
