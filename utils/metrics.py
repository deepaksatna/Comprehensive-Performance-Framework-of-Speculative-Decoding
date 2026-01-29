#!/usr/bin/env python3
"""
Metrics utilities for Speculative Decoding Benchmark
Beyond the Model - Issue #4
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
import statistics


@dataclass
class InferenceMetrics:
    """Metrics for inference performance"""
    ttft_ms: float  # Time to First Token
    tpot_ms: float  # Time per Output Token (Inter-Token Latency)
    total_time_ms: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: float

    @property
    def latency_ms(self) -> float:
        return self.total_time_ms


@dataclass
class SpeculativeMetrics:
    """Metrics specific to speculative decoding"""
    speculation_length: int  # k value
    drafted_tokens: int
    accepted_tokens: int
    rejected_tokens: int

    @property
    def acceptance_rate(self) -> float:
        if self.drafted_tokens == 0:
            return 0.0
        return self.accepted_tokens / self.drafted_tokens

    @property
    def effective_k(self) -> float:
        """Average number of tokens accepted per speculation"""
        return self.accepted_tokens / max(1, self.drafted_tokens / self.speculation_length)


def calculate_speedup(baseline_tps: float, speculative_tps: float) -> float:
    """Calculate speedup factor"""
    if baseline_tps == 0:
        return 0.0
    return speculative_tps / baseline_tps


def calculate_theoretical_speedup(acceptance_rate: float, k: int, draft_ratio: float = 0.1) -> float:
    """
    Calculate theoretical speedup from speculative decoding

    Args:
        acceptance_rate: Average acceptance rate (0-1)
        k: Speculation length
        draft_ratio: Time ratio of draft/target model (~0.1 for TinyLlama/Mistral)

    Returns:
        Theoretical speedup factor
    """
    numerator = 1 + acceptance_rate * k
    denominator = 1 + draft_ratio * k
    return numerator / denominator


def calculate_optimal_k(acceptance_rate: float, draft_ratio: float = 0.1) -> int:
    """
    Calculate optimal speculation length

    Args:
        acceptance_rate: Base acceptance rate for first token
        draft_ratio: Time ratio of draft/target model

    Returns:
        Optimal k value
    """
    import math

    if acceptance_rate <= 0 or acceptance_rate >= 1:
        return 5  # Default

    # Optimal k ≈ -ln(β) / ln(α)
    # Where α = acceptance rate, β = draft_ratio
    try:
        optimal_k = -math.log(draft_ratio) / math.log(acceptance_rate)
        return max(1, min(10, int(optimal_k)))
    except (ValueError, ZeroDivisionError):
        return 5


def percentile(data: List[float], p: float) -> float:
    """Calculate percentile of a list"""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    idx = min(idx, len(sorted_data) - 1)
    return sorted_data[idx]


def aggregate_metrics(metrics_list: List[InferenceMetrics]) -> Dict:
    """Aggregate a list of inference metrics"""
    if not metrics_list:
        return {}

    ttfts = [m.ttft_ms for m in metrics_list]
    tpots = [m.tpot_ms for m in metrics_list if m.tpot_ms > 0]
    tps_list = [m.tokens_per_second for m in metrics_list]
    latencies = [m.total_time_ms for m in metrics_list]

    return {
        "count": len(metrics_list),
        "ttft": {
            "mean": statistics.mean(ttfts),
            "median": statistics.median(ttfts),
            "p95": percentile(ttfts, 95),
            "p99": percentile(ttfts, 99),
            "min": min(ttfts),
            "max": max(ttfts)
        },
        "tpot": {
            "mean": statistics.mean(tpots) if tpots else 0,
            "median": statistics.median(tpots) if tpots else 0,
        },
        "throughput": {
            "mean_per_request": statistics.mean(tps_list),
            "total": sum(m.output_tokens for m in metrics_list) / (sum(latencies) / 1000)
        },
        "latency": {
            "mean": statistics.mean(latencies),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99)
        },
        "tokens": {
            "total_input": sum(m.input_tokens for m in metrics_list),
            "total_output": sum(m.output_tokens for m in metrics_list)
        }
    }


def format_metrics_table(metrics: Dict, title: str = "Metrics") -> str:
    """Format metrics as a readable table"""
    lines = [
        f"\n{'='*50}",
        f" {title}",
        f"{'='*50}",
    ]

    if "ttft" in metrics:
        lines.append("\nTime to First Token (TTFT):")
        lines.append(f"  Mean:   {metrics['ttft']['mean']:.2f} ms")
        lines.append(f"  Median: {metrics['ttft']['median']:.2f} ms")
        lines.append(f"  P95:    {metrics['ttft']['p95']:.2f} ms")
        lines.append(f"  P99:    {metrics['ttft']['p99']:.2f} ms")

    if "tpot" in metrics:
        lines.append("\nTime per Output Token (TPOT):")
        lines.append(f"  Mean:   {metrics['tpot']['mean']:.2f} ms")

    if "throughput" in metrics:
        lines.append("\nThroughput:")
        lines.append(f"  Per Request: {metrics['throughput']['mean_per_request']:.2f} tok/s")
        lines.append(f"  Total:       {metrics['throughput']['total']:.2f} tok/s")

    if "tokens" in metrics:
        lines.append("\nTokens:")
        lines.append(f"  Input:  {metrics['tokens']['total_input']}")
        lines.append(f"  Output: {metrics['tokens']['total_output']}")

    lines.append(f"{'='*50}\n")

    return "\n".join(lines)


# Memory estimation utilities
def estimate_model_memory_gb(params_billions: float, dtype: str = "float16") -> float:
    """Estimate model memory in GB"""
    bytes_per_param = {
        "float32": 4,
        "float16": 2,
        "bfloat16": 2,
        "int8": 1,
        "int4": 0.5
    }
    return params_billions * bytes_per_param.get(dtype, 2)


def estimate_kv_cache_gb(
    batch_size: int,
    seq_length: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    dtype: str = "float16"
) -> float:
    """Estimate KV cache memory in GB"""
    bytes_per_param = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1}
    bytes = bytes_per_param.get(dtype, 2)

    # KV cache: 2 (K and V) * batch * seq * layers * heads * head_dim * bytes
    cache_bytes = 2 * batch_size * seq_length * num_layers * num_heads * head_dim * bytes
    return cache_bytes / (1024 ** 3)


def estimate_speculative_overhead_gb(
    draft_params_b: float,
    speculation_length: int,
    batch_size: int = 1
) -> float:
    """Estimate additional memory for speculative decoding"""
    # Draft model
    draft_memory = estimate_model_memory_gb(draft_params_b)

    # Speculation buffer (~0.1GB per k per batch)
    buffer_memory = 0.02 * speculation_length * batch_size

    return draft_memory + buffer_memory


if __name__ == "__main__":
    # Example usage
    print("Speculative Decoding Metrics Utilities")
    print("-" * 40)

    # Theoretical speedup calculation
    for k in [3, 5, 7, 10]:
        speedup = calculate_theoretical_speedup(acceptance_rate=0.8, k=k)
        print(f"k={k}: Theoretical speedup = {speedup:.2f}x")

    print()

    # Optimal k calculation
    optimal = calculate_optimal_k(acceptance_rate=0.8, draft_ratio=0.1)
    print(f"Optimal k for α=0.8, β=0.1: {optimal}")

    print()

    # Memory estimation
    mistral_mem = estimate_model_memory_gb(7.0)
    tinyllama_mem = estimate_model_memory_gb(1.1)
    kv_cache = estimate_kv_cache_gb(batch_size=1, seq_length=4096,
                                     num_layers=32, num_heads=32, head_dim=128)

    print(f"Mistral-7B memory: {mistral_mem:.1f} GB")
    print(f"TinyLlama-1.1B memory: {tinyllama_mem:.1f} GB")
    print(f"KV Cache (4K context): {kv_cache:.2f} GB")
