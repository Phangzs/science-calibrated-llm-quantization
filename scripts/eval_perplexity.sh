#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python3 scripts/prepare_eval.py --check
stem=DeepSeek-R1-Distill-Llama-70B
base=${BF16_MODEL:-models/$stem-f16.gguf}
quants=${QUANT_DIR:-models}
logs=$(mktemp -d results/local-XXXXXXXX)
echo "Saving separate perplexity logs in $logs"

score() {
  ./llama.cpp/build/bin/llama-perplexity \
    -m "$2" -f data/eval_science_clean.txt \
    -c 512 -b 2048 --chunks -1 -ngl 40 2>&1 | tee "$logs/ppl-$1.log"
  grep -Eq 'Final estimate: PPL = [0-9]+[.][0-9]+ [+]/-' "$logs/ppl-$1.log"
}

score science "$quants/$stem-Q4_K_M-science.gguf"
score bf16 "$base"
score generic "$quants/$stem-Q4_K_M-generic.gguf"
