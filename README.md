# Science-calibrated quantization of DeepSeek-R1-Distill-Llama-70B

This project uses a MetaMathQA importance matrix to quantize [DeepSeek-R1-Distill-Llama-70B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B) to Q4_K_M with llama.cpp. “Science” refers to the math reasoning calibration corpus.

[Download the 42.52 GB GGUF](https://huggingface.co/ErikFeng/DeepSeek-R1-Distill-Llama-70B-Science-Q4_K_M-GGUF) · [Clean evaluation text](data/eval_science_clean.txt) · [Run details and checksums](results/clean/results.json)

> **Evaluation correction.** All 885 nonblank lines in the old `eval_science.txt` also occur in the science calibration text. The file contains fragments of multiline examples. The old `results/ppl_*.txt` and associated prompt timings are superseded. They remain for provenance only. Scores across the two corpora are not directly comparable.

## Results on 128 held-out MetaMathQA examples

The published science quant had the lowest measured perplexity (PPL) on this sample. Its GGUF is **69.9% smaller** than the BF16 reference and its PPL was within **0.11%** of BF16. The paired comparisons leave room for a small improvement or degradation on new examples.

| Model | Size (GB) | PPL ↓ | Reported SE | Prompt tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Published science Q4_K_M | 42.52 | **2.6097** | 0.04361 | 196.50 |
| Rebuilt generic Q4_K_M | 42.52 | 2.6112 | 0.04368 | 171.88 |
| Unsloth BF16 | 141.12 | 2.6125 | 0.04381 | 121.79 |

All three runs used one NVIDIA A100 80 GB PCIe with `llama-perplexity -c 512 -b 2048 --chunks -1 -ngl 40`. Sizes are decimal GB. The science quant processed prompts 1.61× as fast as BF16 in this run. These single-run timings measure prompt processing only. Generation speed and math problem-solving accuracy were outside the scope of this test.

### Paired comparison

Relative change is `100 × (science PPL / reference PPL − 1)`. Negative values favor science. Both 95% intervals cross zero. **The results establish neither superiority nor equivalence.**

| Reference | PPL difference | Relative change | Paired 95% bootstrap interval | Two-sided sign-flip p |
| --- | ---: | ---: | ---: | ---: |
| BF16 | −0.0028 | −0.1072% | −0.3865% to +0.1738% | 0.469 |
| Generic Q4_K_M | −0.0015 | −0.0574% | −0.3246% to +0.1931% | 0.675 |

The runs used identical sequences of 29,801 token IDs including BOS. [The pinned scorer](https://github.com/ggml-org/llama.cpp/blob/ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1/examples/perplexity/perplexity.cpp#L610-L650) evaluated 255 targets in each of 58 full windows (14,790 total) and dropped the final 105 tokens. The SE column comes from each individual run. The paired tests use the same text across models.

The logs record cumulative PPL rounded to four decimals. We reconstructed approximate window losses by differencing successive values of `j × ln(cumulative PPL at window j)`. We paired the models in 29 blocks of two consecutive windows, resampled the blocks jointly 20,000 times and applied a two-sided sign-flip test to the block differences. The analysis is exploratory because examples can cross block boundaries. Using single windows or allowing for rounding gave the same conclusion.

### Which weights were tested?

We evaluated the [published science GGUF](https://huggingface.co/ErikFeng/DeepSeek-R1-Distill-Llama-70B-Science-Q4_K_M-GGUF/tree/edf49b94c91a9b3a39e2d28202db3d35e2e30f5c) unchanged. The reference was [Unsloth’s public BF16 conversion](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF/tree/732dd974083ea5877d7b6d788b36fe7c2e5eab36/BF16). We rebuilt the generic Q4_K_M from that conversion using the [archived WikiText-2 importance matrix](https://github.com/Phangzs/science-calibrated-llm-quantization/blob/36193863bbd23c42d6d1206b773bd587769f33f4/imatrix/imatrix_generic.dat). The original local BF16 and generic files were unavailable for byte comparison. The science and generic matrices record 367 and 4,204 calibration windows respectively, so this comparison cannot isolate the effect of calibration domain alone.

## Verify the holdout and replay the statistics

The [MetaMathQA source](https://huggingface.co/datasets/meta-math/MetaMathQA/tree/aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18) stores multiline questions and answers. The new set keeps 128 complete `User:` / `Assistant:` pairs in source order. The published calibration text matches rows 1–2,001. To cover the longer prefix produced by the preparation script, selection excludes rows 1–20,001.

The filter checks each query and original question against both fields in the excluded prefix and earlier accepted examples. It checks full answers separately. All comparisons use Unicode NFKC, case folding and collapsed whitespace. This guards against normalized duplicates in the science calibration data. It cannot rule out paraphrases or overlap with the base model’s training data.

The [manifest](data/eval_science_clean.manifest.json) records the dataset revision, row numbers and SHA-256 hashes. The [run files](results/clean/) include the configuration, model hashes and log excerpts with all 58 cumulative scores for each model. From the repository root, run the following with Python 3.9+ and the standard library. Both checks work offline without model weights or a GPU.

```bash
python3 scripts/prepare_eval.py --check
python3 scripts/paired_ppl.py
```

To replay selection, use `python3 scripts/prepare_eval.py --out /tmp/metamath-holdout` with a fresh output directory. It retrieves the first 32 MiB of the pinned dataset and checks the output hashes. With a local dataset, use `python3 scripts/prepare_eval.py --check --json /path/to/MetaMathQA-395K.json` instead.

## Rerun the 70B comparison

Use Linux, a C++ toolchain, CMake, CUDA and the Hugging Face `hf` CLI. The commands below target the A100. Allow for about 226 GB of model files plus build and cache space, and enough host RAM for partial GPU offload. Use a fresh `models/` directory for this run. For inference alone, build `llama-cli` and download only the science GGUF.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_CURL=OFF
cmake --build llama.cpp/build -j 8 --target llama-cli llama-perplexity llama-quantize llama-imatrix

hf download ErikFeng/DeepSeek-R1-Distill-Llama-70B-Science-Q4_K_M-GGUF \
  DeepSeek-R1-Distill-Llama-70B-Q4_K_M-science.gguf \
  --revision edf49b94c91a9b3a39e2d28202db3d35e2e30f5c --local-dir models
hf download unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF \
  --include 'BF16/*.gguf' --revision 732dd974083ea5877d7b6d788b36fe7c2e5eab36 --local-dir models
```

Keep all three BF16 shards together and pass the first one to llama.cpp. This comparison uses the **archived** generic matrix. The last argument to `llama-quantize` is the CPU thread count used in the run. Adjust it to your machine.

```bash
export BF16_MODEL=models/BF16/DeepSeek-R1-Distill-Llama-70B-BF16-00001-of-00003.gguf
./llama.cpp/build/bin/llama-quantize --imatrix imatrix/imatrix_generic.dat \
  "$BF16_MODEL" models/DeepSeek-R1-Distill-Llama-70B-Q4_K_M-generic.gguf Q4_K_M 128
bash scripts/eval_perplexity.sh
```

The evaluation script checks the holdout and writes three logs to a fresh `results/local-*` directory. Compare your input hashes and window counts with [the archived run](results/clean/results.json). The paired script replays the archived run from its logs and matching metadata. The older `results/bench_*.md` files come from a separate synthetic benchmark.

## Build new importance matrices and quants

In the pinned `llama-imatrix`, [`--chunk` is an alias for `--from-chunk`](https://github.com/ggml-org/llama.cpp/blob/ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1/common/arg.cpp#L1742-L1747). The old `--chunk 512` [skipped 512 windows](https://github.com/ggml-org/llama.cpp/blob/ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1/examples/imatrix/imatrix.cpp#L447-L454), or 262,144 tokens at a context of 512. Both calibration scripts now use `-c 512 --chunks -1` to process all full windows from the beginning. The scores above predate any rebuild with these corrected settings.

Use the bundled `data/science_calibration.txt` and `data/generic_calibration.txt` with the same `BF16_MODEL` setting as above. For a single local conversion the default path is `models/DeepSeek-R1-Distill-Llama-70B-f16.gguf`.

```bash
bash scripts/run_imatrix_science.sh
bash scripts/run_imatrix_generic.sh
bash scripts/quantize_science.sh
bash scripts/quantize_generic.sh
QUANT_DIR=models/full bash scripts/eval_perplexity.sh
```

The scripts write to `imatrix/full/` and `models/full/` so the archived matrices and published model stay intact. Record new scores separately. The original calibration build used a local patch to replace non-finite values with zero after an `inf detected in blk.3.attn_q.weight` error. The pinned upstream build above does not include that patch. If the error recurs, investigate the input and numerical settings before using the matrix.

## Run the published GGUF

```bash
./llama.cpp/build/bin/llama-cli \
  -m models/DeepSeek-R1-Distill-Llama-70B-Q4_K_M-science.gguf \
  -ngl 40 -c 4096 -n 256 \
  -p "A tank holds 120 liters and drains at 5 liters per minute. When will it be empty?"
```

The GGUF also works in compatible runtimes such as LM Studio. Quantization adds no safety tuning. Verify solutions independently before relying on them.

## Credits and license

Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B), [Unsloth](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF), the [MetaMath authors](https://arxiv.org/abs/2309.12284), the [WikiText contributors](https://huggingface.co/datasets/Salesforce/wikitext) and [llama.cpp](https://github.com/ggml-org/llama.cpp) contributors. This repository’s code and configuration are MIT licensed unless otherwise stated. See the [base model terms](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B#license) and [MetaMathQA dataset card](https://huggingface.co/datasets/meta-math/MetaMathQA) for upstream terms and sources, including GSM8K and MATH.
