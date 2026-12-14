#!/usr/bin/env bash
# 序列稠密化研究的全部实验（docs/04_序列稠密化研究.md）。可续跑：已完成的实验会跳过。
#   bash scripts/run_dense_seq.sh configs/yambda500m.yaml "42"          # 第一轮：所有表示、一个种子
#   REPS="day_base week" bash scripts/run_dense_seq.sh configs/yambda500m.yaml "1 2"   # 指定表示补种子
# 环境变量：PARALLEL（并行数，默认 2），THREADS（每个实验的线程数，默认 2），REPS、INPUTS、GBDT_SETS。
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/yambda500m.yaml}"
SEEDS="${2:-42}"
PY="${PYTHON:-python}"
PARALLEL="${PARALLEL:-2}"
THREADS="${THREADS:-2}"
REPS="${REPS:-day_base day_rich week multires activeday session}"
INPUTS="${INPUTS:-seq wide,seq}"
GBDT_SETS="${GBDT_SETS:-wide wide+ev wide+week wide+ev+week}"

DATA_DIR="$("$PY" -c "import yaml,sys,pathlib;c=yaml.safe_load(open('$CONFIG'));print(pathlib.Path(c['paths']['daily']).parent/'dense_seq')")"
if [[ ! -f "$DATA_DIR/sample_stats.parquet" ]]; then
  "$PY" scripts/dense_seq_build.py --config "$CONFIG"
fi
"$PY" scripts/dense_seq_sparsity.py --config "$CONFIG"
# shellcheck disable=SC2086
"$PY" scripts/dense_seq_gbdt.py --config "$CONFIG" --sets $GBDT_SETS --seeds $SEEDS

jobs=()
for seed in $SEEDS; do
  jobs+=("none wide $seed")
  for inp in $INPUTS; do
    for rep in $REPS; do jobs+=("$rep $inp $seed"); done
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$PARALLEL" -L 1 bash -c \
  "\"$PY\" scripts/dense_seq_train.py --config \"$CONFIG\" --rep \$0 --inputs \$1 --seed \$2 --threads $THREADS \
   > \"/tmp/dense_seq_\$0_\${1/,/+}_\$2.log\" 2>&1 || echo \"失败：\$0 \$1 \$2\""
"$PY" scripts/dense_seq_summary.py --config "$CONFIG"
