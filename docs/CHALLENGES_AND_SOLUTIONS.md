# Speculative Decoding Implementation Challenges

## Date: January 2026
## Platform: OKE with 4x NVIDIA A10 GPUs

---

## Challenge 1: Vocabulary Size Mismatch

### Problem
Speculative decoding requires draft and main model to have IDENTICAL vocabulary sizes.

### Models Tested:
| Model | Vocab Size | Compatible? |
|-------|-----------|-------------|
| Mistral-7B-Instruct-v0.3 | 32,768 | No draft available |
| TinyLlama-1.1B | 32,000 | Mismatch |
| TinyMistral-248M | 32,005 | Close but fails |
| JackFram/llama-68m | 32,000 | Works with Llama/Vicuna |
| Vicuna-7B-v1.5 | 32,000 | Compatible with llama-68m |

### Solution
- Changed main model from Mistral-7B to Vicuna-7B
- Both Vicuna and llama-68m have vocab_size=32,000

---

## Challenge 2: vLLM Version Requirements

### Problem
NGram speculation (no draft model) not supported in vLLM 0.6.0

### Error:
```
ValueError: num_speculative_tokens was provided without speculative_model
```

### Solution
Use draft model approach instead of ngram, or upgrade vLLM

---

## Challenge 3: V2 Block Manager Requirement

### Problem
Speculative decoding requires V2 block manager

### Error:
```
ValueError: Speculative decoding requires usage of the V2 block manager
```

### Solution
Add `--use-v2-block-manager` flag to vLLM args

---

## Challenge 4: NCCL Shared Memory

### Problem
Multi-GPU tensor parallelism fails with shared memory errors

### Error:
```
Error while creating shared memory segment /dev/shm/nccl-xxx (size 9637888)
ncclSystemError: System call failed
```

### Solution
Mount larger shared memory in Kubernetes:
```yaml
volumes:
- name: shm
  emptyDir:
    medium: Memory
    sizeLimit: 16Gi
volumeMounts:
- name: shm
  mountPath: /dev/shm
```

---

## Challenge 5: Container Image Resolution

### Problem
OKE/Podman requires full image paths

### Error:
```
ImageInspectError: short-name resolution enforcing mode
```

### Solution
Use full path: `docker.io/vllm/vllm-openai:v0.6.0`

---

## Challenge 6: NFS Mount from Worker Nodes

### Problem
Worker nodes could not reach NFS mount target

### Solution
Use hostPath (FSS already mounted on workers):
```yaml
volumes:
- name: fss-volume
  hostPath:
    path: /mnt/coecommonfss
    type: Directory
```

---

## Challenge 7: GPU Device Mapping

### Problem
CUDA_VISIBLE_DEVICES="1" caused device mapping issues

### Error:
```
pynvml.NVMLError_InvalidArgument: Invalid Argument
```

### Solution
Request 2 GPUs for speculative decoding to avoid device remapping

---

## Key Learnings

1. **Model Compatibility is Critical**
   - Verify vocab_size before attempting speculative decoding
   - Use `grep vocab_size config.json` to check

2. **vLLM Flags Matter**
   - Always use `--use-v2-block-manager`
   - Set `--gpu-memory-utilization` appropriately

3. **Kubernetes Configuration**
   - Shared memory is essential for multi-GPU
   - Use hostPath for existing FSS mounts

4. **Performance Expectations**
   - Generic draft models: 1.1-1.5x speedup
   - Matched draft models: 2-3x speedup possible

---

*Oracle AI Center of Excellence*
