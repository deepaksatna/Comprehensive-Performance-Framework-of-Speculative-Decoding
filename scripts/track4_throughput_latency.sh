#!/bin/bash
# Track 4: Throughput vs Latency Trade-offs
# Beyond the Model - Issue #4
#
# Analyzes speculative decoding performance at different concurrency levels

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${PROJECT_DIR}/results/track4"
PROFILES_DIR="${PROJECT_DIR}/nsys_profiles/track4"

# Configuration
VLLM_URL="${VLLM_URL:-http://localhost:8000}"
VLLM_BASELINE_URL="${VLLM_BASELINE_URL:-http://localhost:8001}"
NUM_PROMPTS=100
MAX_TOKENS=256
TEMPERATURE=0.7
SPECULATION_LENGTH=5

# Concurrency levels to test
CONCURRENCY_LEVELS=(1 2 4 8 16 32)

echo "=============================================="
echo "Track 4: Throughput vs Latency Trade-offs"
echo "=============================================="
echo "Testing speculative vs baseline at various concurrency levels"
echo "Concurrency levels: ${CONCURRENCY_LEVELS[*]}"
echo "=============================================="

# Create directories
mkdir -p "${RESULTS_DIR}"
mkdir -p "${PROFILES_DIR}"

# Test each concurrency level
for conc in "${CONCURRENCY_LEVELS[@]}"; do
    echo ""
    echo "Testing Concurrency=${conc}..."
    echo "----------------------------------------------"

    # Speculative decoding
    echo "  [Speculative Decoding k=${SPECULATION_LENGTH}]"
    python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
        --url "${VLLM_URL}" \
        --model "mistralai/Mistral-7B-Instruct-v0.3" \
        --num-prompts ${NUM_PROMPTS} \
        --max-tokens ${MAX_TOKENS} \
        --temperature ${TEMPERATURE} \
        --concurrency ${conc} \
        --output "${RESULTS_DIR}/speculative_conc${conc}_results.json"

    # Baseline (if baseline server is available)
    if curl -s "${VLLM_BASELINE_URL}/health" > /dev/null 2>&1; then
        echo "  [Baseline (no speculation)]"
        python3 "${SCRIPT_DIR}/benchmark_speculative.py" \
            --url "${VLLM_BASELINE_URL}" \
            --model "mistralai/Mistral-7B-Instruct-v0.3" \
            --num-prompts ${NUM_PROMPTS} \
            --max-tokens ${MAX_TOKENS} \
            --temperature ${TEMPERATURE} \
            --concurrency ${conc} \
            --output "${RESULTS_DIR}/baseline_conc${conc}_results.json"
    fi
done

# Generate comparison report
echo ""
echo "=============================================="
echo "Generating Track 4 Analysis Report..."
echo "=============================================="

python3 << 'EOF'
import json
from pathlib import Path

results_dir = Path("results/track4")

print("\n" + "="*80)
print("TRACK 4 RESULTS: Throughput vs Latency Trade-offs")
print("="*80)

# Collect results
spec_results = {}
base_results = {}

for f in sorted(results_dir.glob("*.json")):
    with open(f) as fp:
        data = json.load(fp)
        name = f.stem
        conc = int(name.split("conc")[1].split("_")[0])

        result = {
            "ttft": data.get("avg_ttft_ms", 0),
            "p95_ttft": data.get("p95_ttft_ms", 0),
            "tps": data.get("total_tokens_per_second", 0),
            "avg_tps": data.get("avg_tokens_per_second", 0)
        }

        if "speculative" in name:
            spec_results[conc] = result
        else:
            base_results[conc] = result

# Print comparison
print(f"\n{'Conc':<6} {'Spec TPS':<12} {'Base TPS':<12} {'Speedup':<10} {'Spec TTFT':<12} {'Base TTFT':<12}")
print("-"*80)

for conc in sorted(spec_results.keys()):
    spec = spec_results.get(conc, {})
    base = base_results.get(conc, {})

    spec_tps = spec.get("tps", 0)
    base_tps = base.get("tps", 0)
    speedup = spec_tps / base_tps if base_tps > 0 else 0

    spec_ttft = spec.get("ttft", 0)
    base_ttft = base.get("ttft", 0)

    print(f"{conc:<6} {spec_tps:<12.2f} {base_tps:<12.2f} {speedup:<10.2f}x {spec_ttft:<12.2f} {base_ttft:<12.2f}")

print("-"*80)

# Analysis
if spec_results:
    print("\nKey Observations:")
    print("-"*40)

    # Find best concurrency for speculative
    best_conc = max(spec_results.keys(), key=lambda c: spec_results[c]["tps"])
    print(f"1. Peak speculative throughput at concurrency={best_conc}")
    print(f"   Throughput: {spec_results[best_conc]['tps']:.2f} tok/s")

    # Find where speedup is highest
    if base_results:
        speedups = {c: spec_results[c]["tps"] / base_results[c]["tps"]
                    for c in spec_results if c in base_results and base_results[c]["tps"] > 0}
        if speedups:
            best_speedup_conc = max(speedups.keys(), key=lambda c: speedups[c])
            print(f"\n2. Best speedup ({speedups[best_speedup_conc]:.2f}x) at concurrency={best_speedup_conc}")

            # Check if speedup decreases at high concurrency
            low_conc_speedup = speedups.get(1, 0) or speedups.get(2, 0)
            high_conc_speedup = speedups.get(32, 0) or speedups.get(16, 0)
            if low_conc_speedup > high_conc_speedup:
                print(f"\n3. Speculation benefit decreases at high concurrency")
                print(f"   Low concurrency speedup: {low_conc_speedup:.2f}x")
                print(f"   High concurrency speedup: {high_conc_speedup:.2f}x")
                print(f"   Reason: Batching already improves GPU utilization")

print("="*80)

# ASCII visualization
print("\nThroughput Scaling Comparison")
print("-"*50)
max_tps = max(max(r["tps"] for r in spec_results.values()),
              max(r["tps"] for r in base_results.values()) if base_results else 0)

for conc in sorted(spec_results.keys()):
    spec_tps = spec_results[conc]["tps"]
    base_tps = base_results.get(conc, {}).get("tps", 0)

    spec_bar = int((spec_tps / max_tps) * 25) if max_tps > 0 else 0
    base_bar = int((base_tps / max_tps) * 25) if max_tps > 0 else 0

    print(f"C={conc:<2} Spec: {'█' * spec_bar:<25} {spec_tps:.0f}")
    print(f"    Base: {'░' * base_bar:<25} {base_tps:.0f}")
    print()
EOF

echo ""
echo "Track 4 Complete!"
echo "Results saved to: ${RESULTS_DIR}/"
