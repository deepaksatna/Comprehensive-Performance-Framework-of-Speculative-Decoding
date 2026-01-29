#!/bin/bash
# Run All Benchmark Tracks
# Beyond the Model - Issue #4: Speculative Decoding Deep Dive
#
# This script runs all 5 benchmark tracks sequentially

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║     SPECULATIVE DECODING DEEP DIVE - BENCHMARK SUITE             ║"
echo "║              Beyond the Model - Issue #4                         ║"
echo "╠══════════════════════════════════════════════════════════════════╣"
echo "║  Track 1: Draft Model Selection                                  ║"
echo "║  Track 2: Speculation Length Optimization                        ║"
echo "║  Track 3: Acceptance Rate Analysis                               ║"
echo "║  Track 4: Throughput vs Latency Trade-offs                       ║"
echo "║  Track 5: Memory Overhead Profiling                              ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# Configuration
export VLLM_URL="${VLLM_URL:-http://localhost:8000}"
export VLLM_BASELINE_URL="${VLLM_BASELINE_URL:-http://localhost:8001}"

# Check prerequisites
echo -e "${YELLOW}Checking prerequisites...${NC}"

# Check vLLM server
if ! curl -s "${VLLM_URL}/health" > /dev/null 2>&1; then
    echo -e "${RED}Error: vLLM server not reachable at ${VLLM_URL}${NC}"
    echo "Please start vLLM with speculative decoding enabled:"
    echo "  python -m vllm.entrypoints.openai.api_server \\"
    echo "    --model mistralai/Mistral-7B-Instruct-v0.3 \\"
    echo "    --speculative-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\"
    echo "    --num-speculative-tokens 5 \\"
    echo "    --port 8000"
    exit 1
fi
echo -e "${GREEN}✓ vLLM server is running${NC}"

# Check Python dependencies
python3 -c "import aiohttp, yaml" 2>/dev/null || {
    echo -e "${YELLOW}Installing Python dependencies...${NC}"
    pip3 install aiohttp pyyaml --quiet
}
echo -e "${GREEN}✓ Python dependencies installed${NC}"

# Check nvidia-smi
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}✓ NVIDIA GPU available${NC}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo -e "${YELLOW}Warning: nvidia-smi not found. Memory profiling will be limited.${NC}"
fi

# Check nsys
if command -v nsys &> /dev/null; then
    echo -e "${GREEN}✓ Nsight Systems available${NC}"
else
    echo -e "${YELLOW}Warning: nsys not found. GPU profiling will be skipped.${NC}"
fi

echo ""

# Create results directory
mkdir -p "${PROJECT_DIR}/results"

# Track execution
FAILED_TRACKS=()
START_TIME=$(date +%s)

run_track() {
    local track_num=$1
    local track_name=$2
    local script=$3

    echo -e "\n${BLUE}════════════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  TRACK ${track_num}: ${track_name}${NC}"
    echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}\n"

    if bash "${SCRIPT_DIR}/${script}"; then
        echo -e "\n${GREEN}✓ Track ${track_num} completed successfully${NC}"
    else
        echo -e "\n${RED}✗ Track ${track_num} failed${NC}"
        FAILED_TRACKS+=("Track ${track_num}")
    fi
}

# Run each track
run_track 1 "Draft Model Selection" "track1_draft_selection.sh"
run_track 2 "Speculation Length Optimization" "track2_speculation_length.sh"
run_track 3 "Acceptance Rate Analysis" "track3_acceptance_analysis.sh"
run_track 4 "Throughput vs Latency Trade-offs" "track4_throughput_latency.sh"
run_track 5 "Memory Overhead Profiling" "track5_memory_profiling.sh"

# Calculate duration
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
MINUTES=$((DURATION / 60))
SECONDS=$((DURATION % 60))

# Summary
echo -e "\n${BLUE}"
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║                    BENCHMARK SUITE COMPLETE                      ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

echo "Duration: ${MINUTES}m ${SECONDS}s"
echo ""

if [ ${#FAILED_TRACKS[@]} -eq 0 ]; then
    echo -e "${GREEN}All tracks completed successfully!${NC}"
else
    echo -e "${RED}Failed tracks: ${FAILED_TRACKS[*]}${NC}"
fi

echo ""
echo "Results saved to: ${PROJECT_DIR}/results/"
echo ""
echo "Next steps:"
echo "  1. Analyze results: python3 scripts/analyze_results.py"
echo "  2. Generate report: python3 scripts/generate_report.py"
echo "  3. View Nsys profiles in Nsight Systems GUI"
