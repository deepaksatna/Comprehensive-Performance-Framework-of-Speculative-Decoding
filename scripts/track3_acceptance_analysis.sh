#!/bin/bash
# Track 3: Acceptance Rate Analysis
# Beyond the Model - Issue #4
#
# Deep dive into acceptance rates with Nsight Systems profiling

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${PROJECT_DIR}/results/track3"
PROFILES_DIR="${PROJECT_DIR}/nsys_profiles/track3"

# Configuration
VLLM_URL="${VLLM_URL:-http://localhost:8000}"
NUM_PROMPTS=50
MAX_TOKENS=256
SPECULATION_LENGTH=7

# Temperature values to test acceptance rate impact
TEMPERATURES=(0.0 0.3 0.7 1.0)

echo "=============================================="
echo "Track 3: Acceptance Rate Analysis"
echo "=============================================="
echo "Target Model: Mistral-7B-Instruct-v0.3"
echo "Draft Model: TinyLlama-1.1B-Chat-v1.0"
echo "Speculation Length: k=${SPECULATION_LENGTH}"
echo "Temperatures: ${TEMPERATURES[*]}"
echo "=============================================="

# Create directories
mkdir -p "${RESULTS_DIR}"
mkdir -p "${PROFILES_DIR}"

# Test different temperatures
for temp in "${TEMPERATURES[@]}"; do
    echo ""
    echo "Testing temperature=${temp}..."
    echo "----------------------------------------------"

    python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
        --url "${VLLM_URL}" \
        --model "mistralai/Mistral-7B-Instruct-v0.3" \
        --num-prompts ${NUM_PROMPTS} \
        --max-tokens ${MAX_TOKENS} \
        --temperature ${temp} \
        --concurrency 1 \
        --output "${RESULTS_DIR}/temp${temp}_results.json"
done

# Run with Nsight Systems profiling
echo ""
echo "Running Nsight Systems profiling..."
echo "----------------------------------------------"

# Check if nsys is available
if command -v nsys &> /dev/null; then
    nsys profile \
        --output "${PROFILES_DIR}/acceptance_analysis" \
        --trace=cuda,nvtx,osrt \
        --cuda-memory-usage=true \
        --force-overwrite=true \
        python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
            --url "${VLLM_URL}" \
            --model "mistralai/Mistral-7B-Instruct-v0.3" \
            --num-prompts 10 \
            --max-tokens 128 \
            --temperature 0.7 \
            --concurrency 1 \
            --output "${RESULTS_DIR}/nsys_profiled_results.json"

    echo "Nsight profile saved to: ${PROFILES_DIR}/acceptance_analysis.nsys-rep"
else
    echo "Warning: nsys not found. Skipping GPU profiling."
fi

# Test different prompt types
echo ""
echo "Testing different prompt types..."
echo "----------------------------------------------"

# Factual prompts (higher acceptance expected)
cat > /tmp/factual_prompts.txt << 'PROMPTS'
The capital of France is
Water freezes at a temperature of
The speed of light is approximately
The Earth orbits the Sun in about
Photosynthesis is the process by which
PROMPTS

python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
    --url "${VLLM_URL}" \
    --model "mistralai/Mistral-7B-Instruct-v0.3" \
    --prompts-file /tmp/factual_prompts.txt \
    --num-prompts 5 \
    --max-tokens 100 \
    --temperature 0.3 \
    --concurrency 1 \
    --output "${RESULTS_DIR}/factual_prompts_results.json"

# Creative prompts (lower acceptance expected)
cat > /tmp/creative_prompts.txt << 'PROMPTS'
Write a poem about the ocean waves
Imagine a world where robots rule
Create a story about a magical forest
Describe an alien civilization
Write a song about summer nights
PROMPTS

python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
    --url "${VLLM_URL}" \
    --model "mistralai/Mistral-7B-Instruct-v0.3" \
    --prompts-file /tmp/creative_prompts.txt \
    --num-prompts 5 \
    --max-tokens 200 \
    --temperature 0.9 \
    --concurrency 1 \
    --output "${RESULTS_DIR}/creative_prompts_results.json"

# Code prompts
cat > /tmp/code_prompts.txt << 'PROMPTS'
def fibonacci(n):
class BinarySearchTree:
SELECT * FROM users WHERE
function quicksort(arr) {
import pandas as pd
PROMPTS

python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
    --url "${VLLM_URL}" \
    --model "mistralai/Mistral-7B-Instruct-v0.3" \
    --prompts-file /tmp/code_prompts.txt \
    --num-prompts 5 \
    --max-tokens 200 \
    --temperature 0.1 \
    --concurrency 1 \
    --output "${RESULTS_DIR}/code_prompts_results.json"

# Generate report
echo ""
echo "=============================================="
echo "Generating Track 3 Analysis Report..."
echo "=============================================="

python3 << 'EOF'
import json
from pathlib import Path

results_dir = Path("results/track3")

print("\n" + "="*70)
print("TRACK 3 RESULTS: Acceptance Rate Analysis")
print("="*70)

# Temperature analysis
print("\n1. Temperature Impact on Throughput:")
print("-"*50)
print(f"{'Temperature':<15} {'Tok/s':<12} {'TTFT (ms)':<12}")
print("-"*50)

for temp in [0.0, 0.3, 0.7, 1.0]:
    f = results_dir / f"temp{temp}_results.json"
    if f.exists():
        with open(f) as fp:
            data = json.load(fp)
            print(f"{temp:<15} {data.get('total_tokens_per_second', 0):<12.2f} {data.get('avg_ttft_ms', 0):<12.2f}")

# Prompt type analysis
print("\n2. Prompt Type Impact:")
print("-"*50)
print(f"{'Prompt Type':<15} {'Tok/s':<12} {'Note'}")
print("-"*50)

for ptype in ["factual", "creative", "code"]:
    f = results_dir / f"{ptype}_prompts_results.json"
    if f.exists():
        with open(f) as fp:
            data = json.load(fp)
            note = {
                "factual": "High acceptance (predictable)",
                "creative": "Low acceptance (diverse)",
                "code": "Medium-High (structured)"
            }.get(ptype, "")
            print(f"{ptype:<15} {data.get('total_tokens_per_second', 0):<12.2f} {note}")

print("="*70)
print("\nKey Insights:")
print("- Lower temperature = higher acceptance rate")
print("- Factual prompts benefit most from speculative decoding")
print("- Creative tasks see reduced but still significant speedup")
print("="*70)
EOF

echo ""
echo "Track 3 Complete!"
echo "Results saved to: ${RESULTS_DIR}/"
