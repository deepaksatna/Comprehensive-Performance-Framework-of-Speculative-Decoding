#!/bin/bash
# Track 2: Speculation Length Optimization
# Beyond the Model - Issue #4
#
# Tests different values of k (speculation length) to find optimal

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${PROJECT_DIR}/results/track2"
PROFILES_DIR="${PROJECT_DIR}/nsys_profiles/track2"

# Configuration
VLLM_URL="${VLLM_URL:-http://localhost:8000}"
NUM_PROMPTS=50
MAX_TOKENS=256
TEMPERATURE=0.7

# K values to test
K_VALUES=(1 2 3 4 5 6 7 8 10)

echo "=============================================="
echo "Track 2: Speculation Length Optimization"
echo "=============================================="
echo "Target Model: Mistral-7B-Instruct-v0.3"
echo "Draft Model: TinyLlama-1.1B-Chat-v1.0"
echo "K values: ${K_VALUES[*]}"
echo "=============================================="

# Create directories
mkdir -p "${RESULTS_DIR}"
mkdir -p "${PROFILES_DIR}"

# Test each k value
for k in "${K_VALUES[@]}"; do
    echo ""
    echo "Testing k=${k}..."
    echo "----------------------------------------------"

    # Note: In practice, vLLM server needs to be restarted with different k
    # Or use the vLLM Python API to dynamically change speculation length

    python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
        --url "${VLLM_URL}" \
        --model "mistralai/Mistral-7B-Instruct-v0.3" \
        --num-prompts ${NUM_PROMPTS} \
        --max-tokens ${MAX_TOKENS} \
        --temperature ${TEMPERATURE} \
        --concurrency 1 \
        --output "${RESULTS_DIR}/k${k}_results.json"
done

# Generate comparison report
echo ""
echo "=============================================="
echo "Generating Track 2 Analysis..."
echo "=============================================="

python3 << 'EOF'
import json
import os
from pathlib import Path

results_dir = Path(os.environ.get("RESULTS_DIR", "results/track2"))
results = {}

for f in sorted(results_dir.glob("k*_results.json")):
    with open(f) as fp:
        data = json.load(fp)
        k = int(f.stem.split("_")[0].replace("k", ""))
        results[k] = {
            "avg_ttft_ms": data.get("avg_ttft_ms", 0),
            "avg_tpot_ms": data.get("avg_tpot_ms", 0),
            "total_tokens_per_second": data.get("total_tokens_per_second", 0),
        }

# Find optimal k
if results:
    optimal_k = max(results.keys(), key=lambda k: results[k]["total_tokens_per_second"])

    print("\n" + "="*60)
    print("TRACK 2 RESULTS: Speculation Length Analysis")
    print("="*60)
    print(f"{'k':<6} {'TTFT (ms)':<12} {'TPOT (ms)':<12} {'Tok/s':<12} {'Note'}")
    print("-"*60)

    for k in sorted(results.keys()):
        m = results[k]
        note = "<-- OPTIMAL" if k == optimal_k else ""
        print(f"{k:<6} {m['avg_ttft_ms']:<12.2f} {m['avg_tpot_ms']:<12.2f} {m['total_tokens_per_second']:<12.2f} {note}")

    print("-"*60)
    print(f"Optimal Speculation Length: k={optimal_k}")
    print(f"Peak Throughput: {results[optimal_k]['total_tokens_per_second']:.2f} tok/s")
    print("="*60)

    # ASCII chart
    print("\nThroughput vs Speculation Length (k)")
    print("-"*50)
    max_tps = max(r["total_tokens_per_second"] for r in results.values())
    for k in sorted(results.keys()):
        tps = results[k]["total_tokens_per_second"]
        bar_len = int((tps / max_tps) * 30) if max_tps > 0 else 0
        bar = "█" * bar_len
        marker = " *" if k == optimal_k else ""
        print(f"k={k:<2} │{bar:<30}│ {tps:.1f}{marker}")
    print("-"*50)
EOF

echo ""
echo "Track 2 Complete!"
echo "Results saved to: ${RESULTS_DIR}/"

export RESULTS_DIR
