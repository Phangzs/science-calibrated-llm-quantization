#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
matrix=imatrix/full/imatrix_generic.dat
if [[ ! -s "$matrix" ]]; then
  echo "Missing $matrix. Run bash scripts/run_imatrix_generic.sh first." >&2
  exit 1
fi
mkdir -p models/full

./llama.cpp/build/bin/llama-quantize \
  --imatrix "$matrix" \
  "${BF16_MODEL:-models/DeepSeek-R1-Distill-Llama-70B-f16.gguf}" \
  models/full/DeepSeek-R1-Distill-Llama-70B-Q4_K_M-generic.gguf \
  Q4_K_M
