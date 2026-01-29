# Speculative Decoding Deep Dive

## Beyond the Model - Issue #4

**Comprehensive Performance Analysis of Speculative Decoding on OCI OKE**

---

## Executive Summary

This benchmark provides an in-depth analysis of **Speculative Decoding** - a technique that can achieve 2-3x faster LLM inference without quality degradation. We analyze draft model selection, speculation length optimization, acceptance rates, and memory overhead using NVIDIA Nsight Systems profiling.

### Key Results Summary

| Configuration | Baseline (tok/s) | Speculative (tok/s) | Improvement |
|---------------|------------------|---------------------|-------------|
| **1 GPU** | 26.15 | 29.76 | **+13.8%** |
| **2 GPUs (TP=2)** | 37.64 | 44.15 | **+17.3%** |
| **4 GPUs (TP=4)** | 49.03 | 53.25 | **+8.6%** |

**Model Configuration:**
- Main Model: Vicuna-7B-v1.5 (lmsys)
- Draft Model: llama-68m (JackFram)
- Speculative Tokens: 5
- Framework: vLLM v0.6.0

---

## Benchmark Results

### Comprehensive Summary

![Speculative Decoding Summary](plots/speculative_decoding_summary.png)

### Throughput & Latency Comparison

![Speculative Decoding Comparison](plots/speculative_decoding_comparison.png)

### GPU Scaling Analysis

![GPU Scaling with Speculative Decoding](plots/speculative_gpu_scaling.png)

### Per-Request Analysis

![Per-Request Throughput Analysis](plots/speculative_per_request_analysis.png)

---

## Infrastructure

### Hardware Configuration

| Component | Specification |
|-----------|---------------|
| **Platform** | Oracle Kubernetes Engine (OKE) |
| **Node Type** | BM.GPU.A10.4 (Bare Metal) |
| **GPUs** | 4× NVIDIA A10 (24GB each) |
| **Total VRAM** | 96 GB |
| **GPU Interconnect** | PCIe Gen4 (~32 GB/s) |
| **Compute Capability** | 8.6 (Ampere) |
| **Storage** | OCI File Storage Service (FSS) |

### Software Stack

```
vLLM: 0.6.0+ (speculative decoding support)
PyTorch: 2.2.0+
CUDA: 12.1+
NCCL: 2.19.3+
Nsight Systems: 2025.1+
Python: 3.10+
```

### FSS Mount Configuration

```bash
/mnt/coecommonfss/speculative-decoding/
├── models/              # HuggingFace model cache
│   ├── mistral-7b/      # Main model
│   └── tinyllama-1.1b/  # Draft model
├── results/             # Benchmark results (JSON/CSV)
├── profiles/            # Nsys profiles (.nsys-rep)
├── logs/                # Inference logs
└── plots/               # Generated visualizations
```

---

## What is Speculative Decoding?

### The Problem with Autoregressive Decoding

Traditional LLM inference is **memory-bound**, not compute-bound:

```
Standard Decoding (1 token at a time):
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│ Token 1 │───▶│ Token 2 │───▶│ Token 3 │───▶│ Token 4 │
└─────────┘    └─────────┘    └─────────┘    └─────────┘
   ~50ms          ~50ms          ~50ms          ~50ms

Total: 4 tokens × 50ms = 200ms
GPU Utilization: ~10-20% (memory bandwidth limited)
```

### The Speculative Decoding Solution

Use a **small draft model** to predict multiple tokens, then **verify in parallel** with the main model:

```
Speculative Decoding (k=4 speculation):
┌──────────────────────────────────────────────────────────────┐
│  Draft Model (Fast)          Main Model (Verify)             │
│  ┌─────┬─────┬─────┬─────┐   ┌─────────────────────────────┐ │
│  │ d1  │ d2  │ d3  │ d4  │──▶│ Verify all 4 in parallel    │ │
│  └─────┴─────┴─────┴─────┘   └─────────────────────────────┘ │
│     ~5ms total                    ~60ms (single forward)     │
└──────────────────────────────────────────────────────────────┘

If 3/4 accepted: 3 tokens in 65ms vs 150ms = 2.3x speedup!
```

### Key Concepts

| Term | Definition |
|------|------------|
| **Draft Model** | Small, fast model that generates candidate tokens |
| **Target Model** | Main model that verifies draft tokens |
| **Speculation Length (k)** | Number of tokens to speculate ahead |
| **Acceptance Rate** | % of draft tokens accepted by target model |
| **Rejection Sampling** | Probabilistic method to ensure output distribution matches target |

### Mathematical Foundation

The speedup from speculative decoding:

```
Speedup = (1 + α·k) / (1 + β·k)

Where:
- α = acceptance rate (0-1)
- k = speculation length
- β = draft_time / target_time ratio

Example: α=0.8, k=5, β=0.1
Speedup = (1 + 0.8×5) / (1 + 0.1×5) = 5.0 / 1.5 = 3.3x
```

---

## Models Used

### Main Model: Vicuna-7B-v1.5 (lmsys)

| Property | Value |
|----------|-------|
| **Parameters** | 7 Billion |
| **Architecture** | LLaMA-style Transformer |
| **Context Length** | 4,096 tokens |
| **VRAM (FP16)** | ~12.5GB |
| **Vocab Size** | 32,000 |

### Draft Model: llama-68m (JackFram)

| Property | Value |
|----------|-------|
| **Parameters** | 68 Million |
| **Architecture** | LLaMA-style Transformer |
| **Context Length** | 2,048 tokens |
| **VRAM (FP16)** | ~0.13GB |
| **Speed** | ~103x smaller than main model |
| **Vocab Size** | 32,000 (matching!) |

### Why This Pairing?

1. **Vocabulary Compatibility**: Both have identical vocab_size (32,000)
2. **Size Ratio**: ~103:1 (very small draft for fast speculation)
3. **Tokenizer Match**: Both use LLaMA tokenizer family
4. **Memory**: Combined ~13GB fits easily on single A10

> **Note:** Mistral-7B (vocab=32,768) was initially tested but had vocabulary mismatch with available draft models. Switching to Vicuna-7B (vocab=32,000) + llama-68m (vocab=32,000) resolved this issue.

---

## Benchmark Tracks

### Track Overview

| Track | Focus | Key Metrics | Nsys Kernels |
|-------|-------|-------------|--------------|
| **1** | Draft Model Selection | Acceptance rate, speedup | forward_*, attention_* |
| **2** | Speculation Length (k) | Optimal k value | verify_*, sample_* |
| **3** | Acceptance Rate Analysis | Per-token acceptance | speculative_*, rejection_* |
| **4** | Throughput vs Latency | Concurrency effects | batch_*, scheduler_* |
| **5** | Memory Overhead | VRAM efficiency | cudaMalloc*, cudaMemcpy* |

---

## Track 1: Draft Model Selection

### Objective

Compare different draft models to find optimal pairing with Mistral-7B.

### Draft Model Candidates

| Model | Size | Speed Ratio | Expected Acceptance |
|-------|------|-------------|---------------------|
| TinyLlama-1.1B | 1.1B | ~7x faster | 70-80% |
| Phi-2 | 2.7B | ~3x faster | 80-85% |
| Gemma-2B | 2B | ~4x faster | 75-85% |

### Measurements

```bash
# Run Track 1
./scripts/track1_draft_selection.sh

# Metrics collected:
- Acceptance rate per draft model
- End-to-end latency
- Tokens per second
- Draft model overhead
```

### Expected Results

```
┌─────────────────────────────────────────────────────────────┐
│           Draft Model Comparison (k=5)                      │
├─────────────────────────────────────────────────────────────┤
│  TinyLlama-1.1B  ████████████████████░░░░  78% acceptance   │
│  Phi-2 (2.7B)    █████████████████████░░░  82% acceptance   │
│  Gemma-2B        ████████████████████░░░░  79% acceptance   │
├─────────────────────────────────────────────────────────────┤
│  Winner: TinyLlama (best speedup due to faster drafting)    │
└─────────────────────────────────────────────────────────────┘
```

---

## Track 2: Speculation Length Optimization

### Objective

Find optimal speculation length (k) for maximum throughput.

### Test Matrix

| k Value | Draft Tokens | Verify Cost | Trade-off |
|---------|--------------|-------------|-----------|
| k=1 | 1 | Low | Minimal speculation |
| k=3 | 3 | Medium | Conservative |
| k=5 | 5 | Medium-High | Balanced |
| k=7 | 7 | High | Aggressive |
| k=10 | 10 | Very High | Maximum speculation |

### Analysis

```
Optimal k depends on:
1. Acceptance rate decay (α decreases with position)
2. Draft model speed
3. Verification batch cost

k_optimal ≈ -ln(β) / ln(α)

For α=0.8, β=0.15: k_optimal ≈ 8.5
```

### Expected Results

```
Throughput vs Speculation Length (k)
┌────────────────────────────────────────────────────────────┐
│ tok/s                                                      │
│  150 ┤                    ╭──────╮                         │
│  140 ┤               ╭────╯      ╰────╮                    │
│  130 ┤          ╭────╯                ╰────╮               │
│  120 ┤     ╭────╯                          ╰────╮          │
│  110 ┤╭────╯                                    ╰────      │
│  100 ┼╯                                                    │
│   90 ┤                                                     │
│      └────┬────┬────┬────┬────┬────┬────┬────┬────┬────   │
│           1    2    3    4    5    6    7    8    9   10   │
│                        Speculation Length (k)              │
└────────────────────────────────────────────────────────────┘
Peak at k=5-6 (sweet spot between speculation and verification cost)
```

---

## Track 3: Acceptance Rate Analysis

### Objective

Deep dive into token-level acceptance patterns using Nsight Systems.

### Measurements

1. **Position-based acceptance**: How acceptance rate varies by token position
2. **Prompt-type impact**: Different prompts → different acceptance
3. **Temperature effects**: Higher temperature → lower acceptance

### Nsys Profiling Targets

```
CUDA Kernels to analyze:
├── speculative_sampling_kernel
├── rejection_sampling_kernel
├── verify_tokens_kernel
├── draft_forward_kernel
└── target_verify_kernel

NVTX Ranges:
├── "draft_generation"
├── "parallel_verification"
├── "acceptance_decision"
└── "token_adjustment"
```

### Expected Results

```
Acceptance Rate by Token Position (k=7)
┌────────────────────────────────────────────────────────────┐
│ Accept%                                                    │
│  95% ┤█                                                    │
│  90% ┤██                                                   │
│  85% ┤███                                                  │
│  80% ┤████                                                 │
│  75% ┤█████                                                │
│  70% ┤██████                                               │
│  65% ┤███████                                              │
│      └──┬───┬───┬───┬───┬───┬───┬──                       │
│         1   2   3   4   5   6   7                          │
│              Token Position in Speculation                 │
└────────────────────────────────────────────────────────────┘
Observation: Acceptance decays ~5% per position
```

---

## Track 4: Throughput vs Latency Trade-offs

### Objective

Analyze how speculative decoding performs under different concurrency levels.

### Test Matrix

| Concurrency | Batch Size | Expected Behavior |
|-------------|------------|-------------------|
| 1 | 1 | Maximum latency benefit |
| 4 | 4 | Balanced |
| 8 | 8 | Throughput focused |
| 16 | 16 | High throughput, reduced spec benefit |
| 32 | 32 | Batching dominates |

### Key Insight

```
Speculative Decoding Benefit vs Concurrency:
┌────────────────────────────────────────────────────────────┐
│                                                            │
│  Low Concurrency (1-4):   High speculation benefit (2-3x)  │
│  ├── Memory-bound → speculation helps                      │
│  └── Full GPU utilization per request                      │
│                                                            │
│  High Concurrency (16+):  Reduced benefit (1.2-1.5x)       │
│  ├── Batching already improves utilization                 │
│  └── Verification batch overhead increases                 │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

---

## Track 5: Memory Overhead Profiling

### Objective

Measure additional VRAM required for speculative decoding.

### Memory Components

| Component | Baseline | With Speculation | Delta |
|-----------|----------|------------------|-------|
| Main Model | ~14GB | ~14GB | 0 |
| Draft Model | 0 | ~2.5GB | +2.5GB |
| KV Cache (Main) | ~2GB | ~2GB | 0 |
| KV Cache (Draft) | 0 | ~0.3GB | +0.3GB |
| Speculation Buffer | 0 | ~0.2GB | +0.2GB |
| **Total** | ~16GB | ~19GB | **+3GB (~19%)** |

### Nsys Memory Profiling

```bash
nsys profile --gpu-memory-usage=true \
    --cuda-memory-usage=true \
    python benchmark_speculative.py
```

---

## Quick Start

### 1. Prerequisites

```bash
# Verify OKE cluster access
kubectl get nodes -l nvidia.com/gpu=true

# Check GPU availability
kubectl describe node <gpu-node> | grep -A5 "Allocatable"

# Verify FSS mount
kubectl exec -it <pod> -- ls -la /mnt/coecommonfss/
```

### 2. Deploy vLLM with Speculative Decoding

```bash
# Apply deployment
kubectl apply -f k8s/vllm-speculative-deploy.yaml

# Wait for pod ready
kubectl wait --for=condition=ready pod -l app=vllm-speculative -n bench --timeout=600s

# Check logs
kubectl logs -f -l app=vllm-speculative -n bench
```

### 3. Run All Tracks

```bash
# SSH to benchmark pod or run from client
./scripts/run_all_tracks.sh

# Or run individual tracks
./scripts/track1_draft_selection.sh
./scripts/track2_speculation_length.sh
./scripts/track3_acceptance_analysis.sh
./scripts/track4_throughput_latency.sh
./scripts/track5_memory_profiling.sh
```

### 4. Generate Report

```bash
# Analyze results and generate plots
python scripts/analyze_results.py

# Generate benchmark report
python scripts/generate_report.py
```

---

## Project Structure

```
speculative-decoding/
├── README.md                    # This file
├── BENCHMARK_REPORT.md          # Detailed results (generated)
├── configs/
│   ├── base_config.yaml         # Base vLLM configuration
│   ├── speculative_config.yaml  # Speculative decoding settings
│   └── track_configs/           # Per-track configurations
├── k8s/
│   ├── namespace.yaml
│   ├── vllm-speculative-deploy.yaml
│   ├── vllm-baseline-deploy.yaml
│   └── benchmark-pod.yaml
├── scripts/
│   ├── run_all_tracks.sh
│   ├── track1_draft_selection.sh
│   ├── track2_speculation_length.sh
│   ├── track3_acceptance_analysis.sh
│   ├── track4_throughput_latency.sh
│   ├── track5_memory_profiling.sh
│   ├── benchmark_speculative.py
│   ├── analyze_results.py
│   └── generate_cover_image.py
├── tracks/
│   ├── track1/                  # Draft selection results
│   ├── track2/                  # Speculation length results
│   ├── track3/                  # Acceptance analysis results
│   ├── track4/                  # Throughput/latency results
│   └── track5/                  # Memory profiling results
├── results/                     # Aggregated results
├── plots/                       # Generated visualizations
├── nsys_profiles/              # Nsight Systems profiles
└── utils/
    ├── metrics.py
    └── plotting.py
```

---

## References

1. [Leviathan et al. - "Fast Inference from Transformers via Speculative Decoding"](https://arxiv.org/abs/2211.17192)
2. [vLLM Speculative Decoding Documentation](https://docs.vllm.ai/en/latest/serving/spec_decode.html)
3. [Chen et al. - "Accelerating Large Language Model Decoding with Speculative Sampling"](https://arxiv.org/abs/2302.01318)

---

## Framework Portability & Scalability

> **This is a reusable benchmarking framework** designed to be portable across different GPU configurations and cloud environments. While our benchmarks were conducted on NVIDIA A10 GPUs, the framework scales to enterprise-grade hardware.

### Supported GPU Configurations

| GPU | VRAM | Speculative Support | Expected Throughput | Best For |
|-----|------|---------------------|---------------------|----------|
| **A10** | 24GB | Full | ~30-55 tok/s | Development, Testing |
| **A100 40GB** | 40GB | Full | ~80-150 tok/s | Production Workloads |
| **A100 80GB** | 80GB | Full | ~100-200 tok/s | Large Models (13B-30B) |
| **H100 80GB** | 80GB | Full + FP8 | ~200-400 tok/s | Maximum Performance |
| **L4** | 24GB | Full | ~25-50 tok/s | Cost-Optimized Cloud |

### Scaling to Enterprise Hardware

```
Framework Adaptability:
┌─────────────────────────────────────────────────────────────────┐
│  This Framework          →    Your Environment                  │
├─────────────────────────────────────────────────────────────────┤
│  A10 (24GB)              →    A100/H100 (40-80GB)              │
│  OCI OKE                 →    Any Kubernetes (EKS, GKE, AKS)   │
│  Vicuna-7B               →    Llama-70B, Mixtral, etc.         │
│  llama-68m draft         →    Model-specific draft models       │
│  vLLM                    →    TensorRT-LLM, TGI (with mods)    │
└─────────────────────────────────────────────────────────────────┘
```

For **NVLink-equipped systems** (DGX, HGX), tensor parallelism can be combined with speculative decoding for even larger models (70B+).

---

## Prerequisites: Before You Start Benchmarking

> **Critical considerations before running speculative decoding benchmarks**

### 1. Vocabulary Size Matching (CRITICAL)

The **#1 cause of speculative decoding failures** is vocabulary size mismatch between draft and main models.

```
MUST MATCH: vocab_size of draft model == vocab_size of main model

Example (WORKS):
  Vicuna-7B (vocab=32,000) + llama-68m (vocab=32,000) ✓

Example (FAILS):
  Mistral-7B (vocab=32,768) + TinyLlama (vocab=32,000) ✗
```

**How to check vocabulary size:**
```python
from transformers import AutoTokenizer

# Check main model
main_tokenizer = AutoTokenizer.from_pretrained("lmsys/vicuna-7b-v1.5")
print(f"Main model vocab: {main_tokenizer.vocab_size}")  # 32000

# Check draft model
draft_tokenizer = AutoTokenizer.from_pretrained("JackFram/llama-68m")
print(f"Draft model vocab: {draft_tokenizer.vocab_size}")  # 32000
```

### 2. Recommended Model Pairings

| Main Model | Vocab Size | Compatible Draft Models |
|------------|------------|------------------------|
| **Llama-2-7B/13B/70B** | 32,000 | llama-68m, llama-160m |
| **Vicuna-7B/13B** | 32,000 | llama-68m, llama-160m |
| **CodeLlama-7B/13B** | 32,000 | llama-68m |
| **Mistral-7B** | 32,768 | *No small draft available* - use GPU scaling instead |
| **Llama-3-8B/70B** | 128,256 | *Requires Llama-3 based draft* |

### 3. Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU VRAM** | 16GB | 24GB+ |
| **System RAM** | 32GB | 64GB+ |
| **Storage** | 100GB SSD | 500GB NVMe |
| **CUDA** | 11.8+ | 12.1+ |

### 4. Software Stack

```bash
# Required versions
vLLM >= 0.6.0           # Speculative decoding support
PyTorch >= 2.2.0        # CUDA 12.x support
CUDA >= 12.1            # For optimal performance
Python >= 3.10          # Type hints, async features
```

### 5. Key vLLM Flags for Speculative Decoding

```bash
# Essential flags
--speculative-model <draft_model>      # Draft model path/name
--num-speculative-tokens 5             # Tokens to speculate (3-7 optimal)
--use-v2-block-manager                 # Required for speculation

# Optional optimizations
--speculative-disable-by-batch-size 8  # Disable spec at high batch
--tensor-parallel-size N               # Multi-GPU support
```

### 6. Common Pitfalls to Avoid

| Pitfall | Solution |
|---------|----------|
| Vocab mismatch | Always verify vocab_size before pairing |
| Missing v2 block manager | Add `--use-v2-block-manager` flag |
| NCCL errors (multi-GPU) | Mount shared memory: `emptyDir` with `medium: Memory` |
| OOM errors | Reduce `--max-model-len` or use quantization |
| Low acceptance rate | Try different draft model or reduce `k` |

---

## Quick Start Checklist

```bash
# Pre-flight checklist before benchmarking:
□ 1. Verify vocab_size match between main and draft models
□ 2. Ensure vLLM >= 0.6.0 installed
□ 3. Check GPU VRAM is sufficient for both models
□ 4. Configure --use-v2-block-manager flag
□ 5. Set appropriate --num-speculative-tokens (start with 5)
□ 6. For multi-GPU: configure shared memory for NCCL
□ 7. Download models to local storage (avoid HF rate limits)
```

---

## Adapting This Framework

To use this framework with your own models:

1. **Clone the repository structure**
2. **Update model configurations** in `configs/`
3. **Modify K8s deployments** in `k8s/` for your cluster
4. **Run benchmark scripts** from `scripts/`
5. **Generate plots** using `scripts/plot_speculative_decoding.py`

```bash
# Example: Adapting for A100 with Llama-2-70B
vim configs/speculative_config.yaml
# Change: model: meta-llama/Llama-2-70b-hf
# Change: draft_model: JackFram/llama-160m
# Change: tensor_parallel_size: 4

kubectl apply -f k8s/vllm-speculative-deploy.yaml
./scripts/run_all_tracks.sh
```

---

## References

1. [Leviathan et al. - "Fast Inference from Transformers via Speculative Decoding"](https://arxiv.org/abs/2211.17192)
2. [vLLM Speculative Decoding Documentation](https://docs.vllm.ai/en/latest/serving/spec_decode.html)
3. [Chen et al. - "Accelerating Large Language Model Decoding with Speculative Sampling"](https://arxiv.org/abs/2302.01318)

---

## GitHub Repository

**Open Source Framework:** [https://github.com/deepaksatna/Comprehensive-Performance-Framework-of-Speculative-Decoding](https://github.com/deepaksatna/Comprehensive-Performance-Framework-of-Speculative-Decoding)

---

*Part of the "Beyond the Model" Newsletter Series - Issue #4*
*Oracle AI Center of Excellence*
