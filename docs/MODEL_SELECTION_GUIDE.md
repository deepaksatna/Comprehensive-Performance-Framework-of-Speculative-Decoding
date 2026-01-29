# Speculative Decoding Model Selection Guide

## Quick Reference: Model Compatibility Matrix

| Main Model | Vocab Size | Compatible Draft Models | Notes |
|------------|------------|------------------------|-------|
| Llama-2-7B/13B | 32,000 | llama-68m, TinyLlama | Best results |
| Vicuna-7B/13B | 32,000 | llama-68m, TinyLlama | Good results |
| CodeLlama | 32,000 | llama-68m | Works for code |
| Mistral-7B | 32,768 | None available | No small draft exists |
| Mixtral-8x7B | 32,000 | llama-68m (if fits in memory) | Very large |
| Llama-3-8B | 128,256 | None available | Very different tokenizer |
| Qwen-7B | 151,936 | None available | Unique tokenizer |

---

## How to Choose Models for Speculative Decoding

### Step 1: Check Vocabulary Size

```bash
# Check vocab size of your models
grep vocab_size /path/to/model/config.json
```

**CRITICAL:** Draft and main model vocab_size MUST be identical!

### Step 2: Recommended Model Pairs

#### For General Text Generation:
```
Main: lmsys/vicuna-7b-v1.5 (vocab: 32000)
Draft: JackFram/llama-68m (vocab: 32000)
Expected Speedup: 1.1-1.5x
```

#### For Code Generation:
```
Main: codellama/CodeLlama-7b-hf (vocab: 32000)
Draft: JackFram/llama-68m (vocab: 32000)
Expected Speedup: 1.2-1.8x
```

#### For Maximum Performance:
```
Main: Any Llama-2 based model
Draft: Custom distilled version (train your own)
Expected Speedup: 2-3x
```

### Step 3: Draft Model Size Guidelines

| Main Model Size | Recommended Draft Size | Ratio |
|-----------------|----------------------|-------|
| 7B | 60M - 160M | ~50-100x smaller |
| 13B | 100M - 500M | ~25-100x smaller |
| 30B+ | 500M - 1B | ~30-60x smaller |

---

## vLLM Configuration for Speculative Decoding

### Basic Setup
```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/main/model \
  --speculative-model /path/to/draft/model \
  --num-speculative-tokens 5 \
  --use-v2-block-manager \
  --gpu-memory-utilization 0.90
```

### Kubernetes Deployment
```yaml
args:
- "--model"
- "/path/to/main/model"
- "--speculative-model"
- "/path/to/draft/model"
- "--num-speculative-tokens"
- "5"
- "--use-v2-block-manager"
- "--gpu-memory-utilization"
- "0.90"
- "--max-model-len"
- "4096"
```

### Important Flags
| Flag | Description | Default |
|------|-------------|---------|
| --num-speculative-tokens | Tokens draft model predicts | 5 |
| --use-v2-block-manager | Required for spec decode | Required |
| --speculative-draft-tensor-parallel-size | TP for draft model | 1 |

---

## Common Issues and Solutions

### Issue 1: Vocabulary Size Mismatch
```
AssertionError: Draft model vocab size (32000) does not match 
target model vocab size (32768)
```
**Solution:** Find a draft model with matching vocab, or use different main model

### Issue 2: V2 Block Manager Required
```
ValueError: Speculative decoding requires usage of the V2 block manager
```
**Solution:** Add `--use-v2-block-manager` flag

### Issue 3: NCCL Shared Memory Error
```
Error while creating shared memory segment /dev/shm/nccl-xxx
```
**Solution:** Mount larger shared memory in Kubernetes:
```yaml
volumes:
- name: shm
  emptyDir:
    medium: Memory
    sizeLimit: 16Gi
```

### Issue 4: GPU Memory Issues
**Solution:** Reduce `--gpu-memory-utilization` or use smaller draft model

---

## Performance Expectations

### Factors Affecting Speedup:
1. **Draft Model Quality** - Better match = higher acceptance rate
2. **Task Type** - Repetitive tasks benefit more
3. **Sequence Length** - Longer sequences see more benefit
4. **num_speculative_tokens** - Tune between 3-8

### Expected Speedups:
| Draft Model Type | Expected Speedup |
|------------------|------------------|
| Generic small model | 1.1-1.5x |
| Same-family model | 1.3-2.0x |
| Distilled/pruned version | 2.0-3.0x |
| EAGLE/Medusa heads | 2.5-4.0x |

---

## Alternative Approaches

### When Speculative Decoding Is Not Viable:

1. **Tensor Parallelism** - Split model across GPUs
   - 2 GPUs: ~1.6x speedup
   - 4 GPUs: ~2.3x speedup

2. **Quantization** - Reduce model precision
   - INT8: ~1.5-2x speedup
   - INT4: ~2-3x speedup

3. **Continuous Batching** - vLLM default
   - Better throughput with multiple requests

---

## Model Download Commands

```bash
# Using huggingface_hub
from huggingface_hub import snapshot_download

# Download Vicuna-7B (main model)
snapshot_download(repo_id="lmsys/vicuna-7b-v1.5", local_dir="./vicuna-7b")

# Download llama-68m (draft model)
snapshot_download(repo_id="JackFram/llama-68m", local_dir="./llama-68m")
```

---

*Oracle AI Center of Excellence | January 2026*
