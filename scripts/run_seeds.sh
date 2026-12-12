#!/usr/bin/env bash
# 同一配置下用多个随机种子重跑全部实验，看模型之间的差距是否稳定。用法：
#   bash scripts/run_seeds.sh configs/yambda500m.yaml 1 2 3 4
# 每个种子的产物写到 <output_dir>_seed<种子>/，已有指标的步骤会跳过（可中断后续跑）。
# 先给所有种子跑不需要预训练的实验（GBDT、端到端从零、纯宽表），再跑预训练和依赖它的实验，
# 这样中途停下也能先拿到最关键的对比。PARALLEL 控制同时跑几个种子（默认 2），THREADS 是每个的 CPU 线程数。
# 跑完后用 scripts/summarize_seeds.py 汇总。
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; shift
SEEDS=("$@")
PY="${PYTHON:-python}"
PARALLEL="${PARALLEL:-2}"
THREADS="${THREADS:-2}"
BASE_OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['paths']['output_dir'])" "$CONFIG")

one() {  # one <阶段> <种子>
  local phase="$1" s="$2" out="${BASE_OUT}_seed$2"
  local set=(--set "seed=$s" "paths.output_dir=$out" "train.num_threads=$THREADS")
  local m="$out/metrics"
  mkdir -p "$out"
  {
    if [[ "$phase" == 1 ]]; then
      [[ -f "$out/seq_cache/meta.json" ]] || "$PY" scripts/build_sequences.py --config "$CONFIG" "${set[@]}"
      [[ -f "$m/gbdt_wide.json" ]] || "$PY" scripts/gbdt_baseline.py --config "$CONFIG" "${set[@]}"
      [[ -f "$m/finetune_transformer_wide+seq_scratch.json" ]] || \
        "$PY" scripts/finetune.py --config "$CONFIG" "${set[@]}" --inputs wide,seq --init scratch
      [[ -f "$m/finetune_transformer_wide_scratch.json" ]] || \
        "$PY" scripts/finetune.py --config "$CONFIG" "${set[@]}" --inputs wide --init scratch
    else
      [[ -f "$out/pretrain/encoder_joint.pt" ]] || "$PY" scripts/pretrain.py --config "$CONFIG" "${set[@]}"
      [[ -f "$m/probe_pretrained.json" ]] || "$PY" scripts/linear_probe.py --config "$CONFIG" "${set[@]}"
      [[ -f "$m/finetune_transformer_wide+seq_pretrained.json" ]] || \
        "$PY" scripts/finetune.py --config "$CONFIG" "${set[@]}" --inputs wide,seq --init pretrained
      [[ -f "$m/finetune_transformer_seq_pretrained.json" ]] || \
        "$PY" scripts/finetune.py --config "$CONFIG" "${set[@]}" --inputs seq --init pretrained
      "$PY" scripts/report.py --config "$CONFIG" "${set[@]}" > /dev/null
    fi
  } >> "$out/run.log" 2>&1
  echo "种子 $s 阶段 $phase 完成"
}
export -f one
export CONFIG PY THREADS BASE_OUT

for phase in 1 2; do
  printf '%s\n' "${SEEDS[@]}" | xargs -P "$PARALLEL" -I{} bash -c "one $phase {}"
done
