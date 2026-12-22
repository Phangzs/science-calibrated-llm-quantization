"""Reproduce the 128-record clean comparison from results.json and three PPL logs.

Each 512-token window has 255 scored targets. llama.cpp prints the cumulative
perplexity to four decimals, so j * log(PPL_j) is an approximate sum of j
window-mean log losses. Difference those sums before comparing paired blocks.
See ggml-org/llama.cpp ec7f3ac9a, examples/perplexity/perplexity.cpp lines 610–650.

The primary analysis uses 29 nonoverlapping pairs of consecutive windows.
Single windows are a sensitivity check. The bootstrap assumes representative,
roughly independent blocks. The sign-flip test also assumes sign symmetry
under the null. Examples may cross boundaries, so inference is exploratory.
"""

import argparse
import bisect
import json
import math
from pathlib import Path
import random
import re


WINDOWS = 58
HALF_UNIT = 0.00005
DRAWS = 20_000
EVAL_SHA = "d6007a7dda1f611b28a8a04d3d4714f08e793660611a27de3bb65e9eaca072c2"
TOKEN_SHA = "e9fe8bc785f8324a53f3304a8ce85a94eb2e1746db9f9b0a424c038807b31371"


def read_curve(path, score):
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(encoding="utf-8", errors="replace"))
    if not re.search(r"calculating perplexity over 58 chunks, n_ctx=512\b", text):
        raise ValueError(f"{path.name} must use 58 windows of 512 tokens")
    pairs = re.findall(r"\[(\d+)\]\s*(\d+\.\d{4}),", text)
    if [int(j) for j, _ in pairs] != list(range(1, WINDOWS + 1)):
        raise ValueError(f"{path.name} needs consecutive cumulative scores from 1 to 58")
    curve = [float(v) for _, v in pairs]
    final = re.findall(r"Final estimate:\s*PPL\s*=\s*(\d+\.\d{4})\s*\+/-", text)
    if (len(final) != 1 or float(final[0]) != curve[-1] or score["ppl"] != curve[-1]
            or not all(math.isfinite(v) and v >= 1 for v in curve)
            or score["chunks"] != WINDOWS or score["scored_targets"] != WINDOWS * 255):
        raise ValueError(f"{path.name} has invalid scores or disagrees with results.json")
    return curve


def log_ratio_bounds(a, b):
    """Propagate half a printed unit in opposite directions for the two models."""
    return (math.log((a - HALF_UNIT) / (b + HALF_UNIT)),
            math.log((a + HALF_UNIT) / (b - HALF_UNIT)))


def percentile(values, p):
    x = p * (len(values) - 1)
    i = int(x)
    return values[i] + (x - i) * (values[i + 1] - values[i])


def bootstrap(a, b, width):
    rng = random.Random(7042 + width)
    endpoints = []
    for j in range(width, WINDOWS + 1, width):
        x, y = a[j - 1], b[j - 1]
        lo, hi = log_ratio_bounds(x, y)
        endpoints.append((j * math.log(x / y), j * lo, j * hi))

    blocks = len(endpoints)
    central, lower, upper = [], [], []
    for _ in range(DRAWS):
        counts = [0] * (blocks + 1)
        for idx in rng.choices(range(blocks), k=blocks):
            counts[idx] += 1
        estimate = low = high = 0.0
        for i, (mid, left, right) in enumerate(endpoints):
            # Each cumulative endpoint ends one block and starts the next.
            # Combine its two weights before bounding the shared rounding error.
            weight = counts[i] - counts[i + 1]
            estimate += weight * mid
            low += weight * (left if weight > 0 else right)
            high += weight * (right if weight > 0 else left)
        central.append(estimate / WINDOWS)
        lower.append(low / WINDOWS)
        upper.append(high / WINDOWS)

    central.sort()
    interval = percentile(central, 0.025), percentile(central, 0.975)
    envelope = percentile(sorted(lower), 0.025), percentile(sorted(upper), 0.975)
    return interval, envelope


def paired_sign_flip(a, b):
    """Count all 2**29 sign assignments using two lists of partial sums."""
    def block_losses(curve):
        sums = [0.0] + [j * math.log(curve[j - 1]) for j in range(2, WINDOWS + 1, 2)]
        return [(end - start) / 2 for start, end in zip(sums, sums[1:])]

    def signed_sums(values):
        sums = [0]
        for x in values:
            sums = [s + term for s in sums for term in (x, -x)]
        return sums

    # Integer units of 1e-12 nats avoid floating-point tie-breaking.
    diffs = [round((x - y) * 1e12) for x, y in zip(block_losses(a), block_losses(b))]
    observed = abs(sum(diffs))
    if observed == 0:
        return 1.0
    cut = len(diffs) // 2
    right = sorted(signed_sums(diffs[cut:]))
    extreme = 0
    for left in signed_sums(diffs[:cut]):
        extreme += bisect.bisect_right(right, -observed - left)
        extreme += len(right) - bisect.bisect_left(right, observed - left)
    return extreme / (2 ** len(diffs))


def percent(bounds):
    return "[" + ", ".join(f"{100 * math.expm1(v):+.4f}%" for v in bounds) + "]"


def main():
    parser = argparse.ArgumentParser(description="Compare paired cumulative perplexity logs offline.")
    parser.add_argument("results", type=Path, nargs="?", default=Path("results/clean"),
                        help="Results directory (default results/clean)")
    root = parser.parse_args().results
    meta = json.loads((root / "results.json").read_text(encoding="utf-8"))
    if meta["eval_sha256"] != EVAL_SHA or meta["tokens_sha256_le_int32"] != TOKEN_SHA:
        raise ValueError("Expected the clean evaluation text and token stream")
    curves = {k: read_curve(root / f"ppl-{k}.log", meta["scores"][k])
              for k in ("science", "bf16", "generic")}
    for model, curve in curves.items():
        print(f"{model:8s}  PPL {curve[-1]:.4f}")
    print(f"Negative changes favor science. {DRAWS:,} paired bootstrap draws per interval.")
    a = curves["science"]
    for model in ("bf16", "generic"):
        b = curves[model]
        delta = math.log(a[-1] / b[-1])
        print(f"\nScience vs {model} · relative PPL {100 * math.expm1(delta):+.4f}%"
              f" · log loss {delta:+.7f} nats/target")
        print(f"  Point estimate allowing for rounding {percent(log_ratio_bounds(a[-1], b[-1]))}")
        print(f"  Two-sided paired sign-flip test on 29 blocks, p = {paired_sign_flip(a, b):.6f}")
        for width in (2, 1):
            ci, envelope = bootstrap(a, b, width)
            print(f"  {WINDOWS // width} blocks of {width} · approximate 95% interval {percent(ci)}")
            print(f"  Conservative envelope allowing for log rounding {percent(envelope)}")
    print("\nExploratory only. Intervals crossing zero establish neither a winner nor equivalence.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Cannot compare logs. {exc}")
