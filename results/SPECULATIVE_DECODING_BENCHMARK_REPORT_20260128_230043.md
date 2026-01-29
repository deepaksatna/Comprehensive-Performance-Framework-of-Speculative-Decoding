# Speculative Decoding Benchmark Report
## Vicuna-7B with llama-68m Draft Model

**Date:** January 28, 2026
**Platform:** Oracle Kubernetes Engine (OKE)
**Hardware:** 4x NVIDIA A10 (24GB VRAM each)
**Framework:** vLLM v0.6.0

---

## Executive Summary

| Configuration | Throughput (tok/s) | Avg Latency (s) | Improvement |
|--------------|-------------------|-----------------|-------------|
| Baseline (1 GPU) | 26.15 | 2.864 | 1.00x |
| Speculative Decoding | 29.76 | 2.078 | **1.14x (14%)** |

### Benchmark Visualizations

![Speculative Decoding Comparison](../plots/speculative_decoding_comparison.png)

![GPU Scaling Analysis](../plots/speculative_gpu_scaling.png)

---

## Test Configuration

### Main Model
- **Name:** Vicuna-7B-v1.5 (lmsys)
- **Parameters:** 7 Billion
- **Vocabulary Size:** 32,000
- **Model Size:** ~12.5 GB

### Draft Model
- **Name:** llama-68m (JackFram)
- **Parameters:** 68 Million
- **Vocabulary Size:** 32,000 (matching!)
- **Model Size:** ~0.13 GB

### Speculative Decoding Settings
- **Speculative Tokens:** 5
- **Block Manager:** V2
- **Acceptance Method:** Rejection Sampler

---

## Detailed Results

### Baseline Performance (No Speculation)
```
Total requests: 20
Total tokens: 1498
Total time: 57.28s
Avg time per request: 2.864s
Avg throughput: 26.15 tokens/second
```

### Speculative Decoding Performance
```
Total requests: 20
Total tokens: 1237
Total time: 41.56s
Avg time per request: 2.078s
Avg throughput: 29.76 tokens/second
```

---

## Analysis

### Observed Speedup: 1.14x (14% improvement)

The moderate improvement is due to:

1. **Draft Model Mismatch**: llama-68m was trained on different data than Vicuna
2. **Low Acceptance Rate**: Draft predictions may not match main model closely
3. **Overhead**: Speculative decoding has verification overhead

### Optimal Conditions for Speculative Decoding

For maximum benefit (2-3x speedup), you need:
- Draft model trained specifically for the main model (e.g., distilled version)
- High acceptance rate (>70%)
- Similar training data between draft and main models

---

## Model Selection Guidelines

### Requirements for Speculative Decoding

1. **CRITICAL: Vocabulary Size Must Match**
   - Draft and main model MUST have identical vocab_size
   - Example: Vicuna-7B (32000) + llama-68m (32000) ✓
   - Example: Mistral-7B (32768) + TinyLlama (32000) ✗

2. **Draft Model Should Be:**
   - 10-100x smaller than main model
   - Trained on similar data distribution
   - Use same tokenizer family
   - Ideally: distilled/pruned version of main model

3. **Recommended Model Pairs:**
   | Main Model | Draft Model | Notes |
   |------------|-------------|-------|
   | Llama-2-7B | JackFram/llama-68m | Good match, same tokenizer |
   | Vicuna-7B | llama-68m | Works, moderate speedup |
   | CodeLlama-7B | llama-68m | Works for code generation |
   | Mistral-7B | Needs Mistral-based draft | No small draft available yet |

---

## Challenges Encountered

### 1. Vocabulary Size Mismatch
- **Problem:** Most small models (TinyLlama, etc.) have vocab_size=32000
- **Solution:** Use Vicuna/Llama models (vocab=32000) instead of Mistral (vocab=32768)

### 2. V2 Block Manager Required
- **Problem:** vLLM requires --use-v2-block-manager for speculative decoding
- **Solution:** Add flag to deployment

### 3. Shared Memory for Multi-GPU
- **Problem:** NCCL shared memory errors
- **Solution:** Mount emptyDir with Memory medium

### 4. GPU Device Mapping
- **Problem:** CUDA_VISIBLE_DEVICES remapping issues
- **Solution:** Request multiple GPUs for speculative decoding

---

## GPU Scaling Results (Mistral-7B)

| Config | Throughput | Speedup |
|--------|-----------|---------|
| 1 GPU | 25.02 tok/s | 1.00x |
| 2 GPUs (TP=2) | 40.74 tok/s | 1.63x |
| 4 GPUs (TP=4) | 57.31 tok/s | 2.29x |

---

## Recommendations

1. **For production speculative decoding:**
   - Use model-specific draft models (distilled versions)
   - Consider EAGLE or Medusa for better results

2. **For Mistral-7B:**
   - No suitable small draft model currently available
   - Consider using GPU tensor parallelism instead (2.29x with 4 GPUs)

3. **For maximum throughput:**
   - Combine speculative decoding + tensor parallelism
   - Use properly matched draft models

---

## Files Generated

### Raw Data
- `benchmark_speculative_*.csv` - Speculative decoding results
- `benchmark_baseline_vicuna_*.csv` - Baseline results

### Reports
- `GPU_SCALING_REPORT_*.md` - Multi-GPU scaling results
- `COMPREHENSIVE_BENCHMARK_REPORT_*.md` - Full benchmark analysis

### Plots
- `../plots/speculative_decoding_comparison.png` - Throughput & latency comparison
- `../plots/speculative_gpu_scaling.png` - GPU scaling analysis
- `../plots/speculative_per_request_analysis.png` - Per-request analysis
- `../plots/speculative_decoding_summary.png` - Comprehensive summary

---

*Oracle AI Center of Excellence | January 2026*
