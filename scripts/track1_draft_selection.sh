#!/bin/bash
# Track 1: Draft Model Selection Benchmark
# Beyond the Model - Issue #4
#
# Compares different draft models with Mistral-7B as target

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${PROJECT_DIR}/results/track1"
PROFILES_DIR="${PROJECT_DIR}/nsys_profiles/track1"

# Configuration
VLLM_URL="${VLLM_URL:-http://localhost:8000}"
NUM_PROMPTS=50
MAX_TOKENS=256
SPECULATION_LENGTH=5
TEMPERATURE=0.7

# Draft models to compare
DRAFT_MODELS=(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    # "microsoft/phi-2"  # Uncomment if available
    # "google/gemma-2b"  # Uncomment if available
)

echo "=============================================="
echo "Track 1: Draft Model Selection"
echo "=============================================="
echo "Target Model: Mistral-7B-Instruct-v0.3"
echo "Speculation Length: k=${SPECULATION_LENGTH}"
echo "Prompts: ${NUM_PROMPTS}"
echo "=============================================="

# Create directories
mkdir -p "${RESULTS_DIR}"
mkdir -p "${PROFILES_DIR}"

# Run baseline (no speculative decoding)
echo ""
echo "[1/4] Running BASELINE (no speculative decoding)..."
echo "----------------------------------------------"

# Note: vLLM server needs to be started without speculative decoding for baseline
python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
    --url "${VLLM_URL}" \
    --model "mistralai/Mistral-7B-Instruct-v0.3" \
    --num-prompts ${NUM_PROMPTS} \
    --max-tokens ${MAX_TOKENS} \
    --temperature ${TEMPERATURE} \
    --concurrency 1 \
    --output "${RESULTS_DIR}/baseline_results.json"

# Run with each draft model
for i in "${!DRAFT_MODELS[@]}"; do
    DRAFT_MODEL="${DRAFT_MODELS[$i]}"
    DRAFT_NAME=$(echo "${DRAFT_MODEL}" | tr '/' '_')

    echo ""
    echo "[$((i+2))/4] Testing Draft Model: ${DRAFT_MODEL}"
    echo "----------------------------------------------"

    # Note: vLLM server needs to be restarted with this draft model
    # This script assumes the server is already configured correctly

    python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
        --url "${VLLM_URL}" \
        --model "mistralai/Mistral-7B-Instruct-v0.3" \
        --num-prompts ${NUM_PROMPTS} \
        --max-tokens ${MAX_TOKENS} \
        --temperature ${TEMPERATURE} \
        --concurrency 1 \
        --output "${RESULTS_DIR}/${DRAFT_NAME}_k${SPECULATION_LENGTH}_results.json"
done

# Generate comparison report
echo ""
echo "=============================================="
echo "Generating Track 1 Comparison Report..."
echo "=============================================="

python3 << 'EOF'
import json
import os
from pathlib import Path

results_dir = Path("${RESULTS_DIR}")
results = {}

for f in results_dir.glob("*.json"):
    with open(f) as fp:
        data = json.load(fp)
        name = f.stem.replace("_results", "")
        results[name] = {
            "avg_ttft_ms": data.get("avg_ttft_ms", 0),
            "avg_tpot_ms": data.get("avg_tpot_ms", 0),
            "total_tokens_per_second": data.get("total_tokens_per_second", 0),
            "successful_requests": data.get("successful_requests", 0)
        }

# Print comparison table
print("\n" + "="*70)
print("TRACK 1 RESULTS: Draft Model Comparison")
print("="*70)
print(f"{'Configuration':<30} {'TTFT (ms)':<12} {'TPOT (ms)':<12} {'Tok/s':<10}")
print("-"*70)

baseline_tps = results.get("baseline", {}).get("total_tokens_per_second", 1)

for name, metrics in sorted(results.items()):
    speedup = metrics["total_tokens_per_second"] / baseline_tps if baseline_tps > 0 else 0
    speedup_str = f"({speedup:.2f}x)" if name != "baseline" else ""
    print(f"{name:<30} {metrics['avg_ttft_ms']:<12.2f} {metrics['avg_tpot_ms']:<12.2f} {metrics['total_tokens_per_second']:<10.2f} {speedup_str}")

print("="*70)
EOF

echo ""
echo "Track 1 Complete!"
echo "Results saved to: ${RESULTS_DIR}/"
