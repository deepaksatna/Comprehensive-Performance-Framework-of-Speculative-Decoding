# Comprehensive Speculative Decoding Benchmark Report
## Vicuna-7B with llama-68m Draft Model on NVIDIA A10 GPUs

**Date:** January 28, 2026
**Platform:** Oracle Kubernetes Engine (OKE)
**Hardware:** 4x NVIDIA A10 (24GB VRAM each)
**Framework:** vLLM v0.6.0

---

## Executive Summary

| Configuration | Baseline (tok/s) | Speculative (tok/s) | Improvement |
|--------------|------------------|---------------------|-------------|
| **1 GPU** | 26.15 | 29.76 | **+13.8%** |
| **2 GPUs (TP=2)** | 37.64 | 44.15 | **+17.3%** |
| **4 GPUs (TP=4)** | 49.03 | 53.25 | **+8.6%** |

---

## GPU Scaling Analysis

### Baseline Scaling (No Speculation)
| GPUs | Throughput | Speedup vs 1 GPU | Efficiency |
|------|-----------|------------------|------------|
| 1 | 26.15 tok/s | 1.00x | 100% |
| 2 | 37.64 tok/s | 1.44x | 72% |
| 4 | 49.03 tok/s | 1.88x | 47% |

### Speculative Decoding Scaling
| GPUs | Throughput | Speedup vs 1 GPU | Efficiency |
|------|-----------|------------------|------------|
| 1 | 29.76 tok/s | 1.00x | 100% |
| 2 | 44.15 tok/s | 1.48x | 74% |
| 4 | 53.25 tok/s | 1.79x | 45% |

---

## Visual Comparison

### Comprehensive Summary
![Speculative Decoding Summary](../plots/speculative_decoding_summary.png)

### Throughput & Latency Comparison
![Speculative Decoding Comparison](../plots/speculative_decoding_comparison.png)

### GPU Scaling Analysis
![GPU Scaling](../plots/speculative_gpu_scaling.png)

### Per-Request Analysis
![Per-Request Analysis](../plots/speculative_per_request_analysis.png)

---

## Configuration Details

### Main Model
- **Model:** Vicuna-7B-v1.5 (lmsys)
- **Parameters:** 7 Billion
- **Vocabulary:** 32,000 tokens
- **Size:** ~12.5 GB

### Draft Model
- **Model:** llama-68m (JackFram)
- **Parameters:** 68 Million
- **Vocabulary:** 32,000 tokens (matching!)
- **Size:** ~0.13 GB
- **Ratio:** 103x smaller than main model

### Speculative Decoding Settings
- Speculative Tokens: 5
- Block Manager: V2
- Acceptance Method: Rejection Sampler

---

## Key Findings

### 1. Speculative Decoding Provides Consistent Improvement
- 8.6% - 17.3% throughput improvement across all GPU configs
- Best improvement at 2 GPUs (+17.3%)

### 2. GPU Scaling Shows Diminishing Returns
- Baseline: 1.88x with 4 GPUs (47% efficiency)
- Speculative: 1.79x with 4 GPUs (45% efficiency)
- Communication overhead increases with more GPUs

### 3. Speculative + Tensor Parallelism Stack
- Can combine both optimizations
- 4 GPU Speculative (53.25 tok/s) = 2.04x vs 1 GPU Baseline (26.15 tok/s)

### 4. Best Configuration Depends on Use Case
| Priority | Recommended Config | Throughput |
|----------|-------------------|------------|
| Cost Efficiency | 1 GPU + Spec Decode | 29.76 tok/s |
| Balanced | 2 GPU + Spec Decode | 44.15 tok/s |
| Maximum Speed | 4 GPU + Spec Decode | 53.25 tok/s |

---

## Recommendations

### For Production Deployment:
1. **Use 2 GPUs with Speculative Decoding** for best efficiency
2. **Match draft model to main model** for better acceptance rates
3. **Consider distilled draft models** for 2-3x improvement potential

### To Improve Speculative Decoding Performance:
1. Train or find a draft model specifically distilled from Vicuna
2. Tune `num_speculative_tokens` (try 3, 5, 7)
3. Use EAGLE or Medusa approaches for better results

---

## Challenges Encountered

1. **Vocabulary Size Matching** - Required switching from Mistral to Vicuna
2. **V2 Block Manager** - Required for speculative decoding
3. **Shared Memory** - Needed for multi-GPU NCCL communication
4. **Model Compatibility** - Limited small draft models available

---

## Files Generated

### Reports
- `COMPREHENSIVE_BENCHMARK_REPORT_*.md` (this file)
- `GPU_SCALING_REPORT_*.md`
- `SPECULATIVE_DECODING_BENCHMARK_REPORT_*.md`

### Raw Data
- `benchmark_baseline_vicuna_*.csv` - Baseline results
- `benchmark_speculative_*.csv` - Speculative decoding results
- `benchmark_*gpu_*.csv` - GPU scaling results

### Plots (Generated)
- `../plots/speculative_decoding_summary.png` - Comprehensive summary
- `../plots/speculative_decoding_comparison.png` - Throughput & latency comparison
- `../plots/speculative_gpu_scaling.png` - GPU scaling analysis
- `../plots/speculative_per_request_analysis.png` - Per-request analysis

### Documentation
- `../docs/MODEL_SELECTION_GUIDE.md`
- `../docs/CHALLENGES_AND_SOLUTIONS.md`

---

*Oracle AI Center of Excellence | January 2026*
