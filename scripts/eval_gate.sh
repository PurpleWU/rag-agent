#!/usr/bin/env bash
# 检索评估门禁：发布/改动后运行，未达标退出码非 0。
# 用法：bash scripts/eval_gate.sh [--offline]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
ARGS=()
if [ "${1:-}" = "--offline" ]; then
  ARGS+=(--offline)
fi
exec "$PY" scripts/retrieval_eval.py \
  --mode hybrid --min-score 0.5 --ks 1,3,5,10 \
  --baseline eval/baseline.json \
  --fail-under hit@5=0.95,mrr@5=0.90,negative_fp_rate=0.10 \
  --max-regression 0.03 \
  ${ARGS[@]+"${ARGS[@]}"}
