#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p imatrix/full

# -c sets the window length. The singular --chunk flag skips initial windows.
./llama.cpp/build/bin/llama-imatrix \
  -m "${BF16_MODEL:-models/DeepSeek-R1-Distill-Llama-70B-f16.gguf}" \
  -f data/science_calibration.txt \
  -c 512 --chunks -1 \
  -ngl 40 \
  --save-frequency 50 \
  -o imatrix/full/imatrix_science.dat
