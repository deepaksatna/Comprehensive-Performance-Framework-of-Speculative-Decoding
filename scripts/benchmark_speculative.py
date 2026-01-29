#!/usr/bin/env python3
"""
Speculative Decoding Benchmark Client
Beyond the Model - Issue #4

Comprehensive benchmarking for speculative decoding with vLLM
"""

import argparse
import asyncio
import json
import time
import statistics
import os
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
import aiohttp
import yaml


@dataclass
class RequestMetrics:
    """Metrics for a single request"""
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    ttft_ms: float  # Time to First Token
    tpot_ms: float  # Time per Output Token
    total_time_ms: float
    tokens_per_second: float
    accepted_tokens: int = 0  # For speculative decoding
    drafted_tokens: int = 0
    acceptance_rate: float = 0.0


@dataclass
class BenchmarkResult:
    """Aggregated benchmark results"""
    config: Dict
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_time_seconds: float
    avg_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    avg_tpot_ms: float
    avg_tokens_per_second: float
    total_tokens_per_second: float
    avg_acceptance_rate: float
    request_metrics: List[Dict]


class SpeculativeBenchmark:
    """Benchmark client for speculative decoding"""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "mistralai/Mistral-7B-Instruct-v0.3",
        timeout: int = 120
    ):
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.results: List[RequestMetrics] = []

    async def send_request(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        session: aiohttp.ClientSession = None
    ) -> Optional[RequestMetrics]:
        """Send a single inference request"""

        url = f"{self.base_url}/v1/completions"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True  # Use streaming to measure TTFT
        }

        start_time = time.perf_counter()
        first_token_time = None
        total_tokens = 0
        response_text = ""

        try:
            async with session.post(
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as response:

                if response.status != 200:
                    print(f"Error: {response.status}")
                    return None

                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line.startswith('data: '):
                        data = line[6:]
                        if data == '[DONE]':
                            break
                        try:
                            chunk = json.loads(data)
                            if 'choices' in chunk and len(chunk['choices']) > 0:
                                delta = chunk['choices'][0].get('text', '')
                                if delta:
                                    if first_token_time is None:
                                        first_token_time = time.perf_counter()
                                    total_tokens += 1
                                    response_text += delta
                        except json.JSONDecodeError:
                            continue

        except asyncio.TimeoutError:
            print("Request timed out")
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None

        end_time = time.perf_counter()

        if first_token_time is None:
            return None

        # Calculate metrics
        total_time_ms = (end_time - start_time) * 1000
        ttft_ms = (first_token_time - start_time) * 1000

        # Estimate prompt tokens (rough approximation)
        prompt_tokens = len(prompt.split()) * 1.3  # Rough estimate

        tpot_ms = (total_time_ms - ttft_ms) / max(total_tokens - 1, 1) if total_tokens > 1 else 0
        tokens_per_second = total_tokens / (total_time_ms / 1000) if total_time_ms > 0 else 0

        return RequestMetrics(
            prompt_tokens=int(prompt_tokens),
            output_tokens=total_tokens,
            total_tokens=int(prompt_tokens) + total_tokens,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_time_ms=total_time_ms,
            tokens_per_second=tokens_per_second
        )

    async def run_benchmark(
        self,
        prompts: List[str],
        max_tokens: int = 256,
        temperature: float = 0.7,
        concurrency: int = 1,
        warmup_requests: int = 3
    ) -> BenchmarkResult:
        """Run benchmark with specified parameters"""

        config = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "concurrency": concurrency,
            "num_prompts": len(prompts),
            "timestamp": datetime.now().isoformat()
        }

        print(f"\n{'='*60}")
        print(f"Starting Benchmark")
        print(f"Model: {self.model}")
        print(f"Prompts: {len(prompts)}")
        print(f"Concurrency: {concurrency}")
        print(f"Max Tokens: {max_tokens}")
        print(f"{'='*60}\n")

        async with aiohttp.ClientSession() as session:
            # Warmup
            print(f"Running {warmup_requests} warmup requests...")
            for i in range(min(warmup_requests, len(prompts))):
                await self.send_request(prompts[i], max_tokens, temperature, session)
            print("Warmup complete.\n")

            # Benchmark
            self.results = []
            start_time = time.perf_counter()

            # Process in batches based on concurrency
            semaphore = asyncio.Semaphore(concurrency)

            async def bounded_request(prompt):
                async with semaphore:
                    result = await self.send_request(prompt, max_tokens, temperature, session)
                    if result:
                        self.results.append(result)
                    return result

            tasks = [bounded_request(prompt) for prompt in prompts]

            # Progress tracking
            completed = 0
            for coro in asyncio.as_completed(tasks):
                await coro
                completed += 1
                if completed % 10 == 0:
                    print(f"Progress: {completed}/{len(prompts)}")

            end_time = time.perf_counter()

        total_time = end_time - start_time

        # Calculate aggregated metrics
        if not self.results:
            print("No successful requests!")
            return None

        ttfts = [r.ttft_ms for r in self.results]
        tpots = [r.tpot_ms for r in self.results if r.tpot_ms > 0]
        tps_list = [r.tokens_per_second for r in self.results]

        total_output_tokens = sum(r.output_tokens for r in self.results)

        result = BenchmarkResult(
            config=config,
            total_requests=len(prompts),
            successful_requests=len(self.results),
            failed_requests=len(prompts) - len(self.results),
            total_time_seconds=total_time,
            avg_ttft_ms=statistics.mean(ttfts),
            p50_ttft_ms=statistics.median(ttfts),
            p95_ttft_ms=sorted(ttfts)[int(len(ttfts) * 0.95)] if len(ttfts) > 20 else max(ttfts),
            p99_ttft_ms=sorted(ttfts)[int(len(ttfts) * 0.99)] if len(ttfts) > 100 else max(ttfts),
            avg_tpot_ms=statistics.mean(tpots) if tpots else 0,
            avg_tokens_per_second=statistics.mean(tps_list),
            total_tokens_per_second=total_output_tokens / total_time,
            avg_acceptance_rate=statistics.mean([r.acceptance_rate for r in self.results]) if any(r.acceptance_rate > 0 for r in self.results) else 0,
            request_metrics=[asdict(r) for r in self.results]
        )

        return result

    def print_results(self, result: BenchmarkResult):
        """Print benchmark results"""

        print(f"\n{'='*60}")
        print("BENCHMARK RESULTS")
        print(f"{'='*60}")
        print(f"Total Requests: {result.total_requests}")
        print(f"Successful: {result.successful_requests}")
        print(f"Failed: {result.failed_requests}")
        print(f"Total Time: {result.total_time_seconds:.2f}s")
        print(f"\nLatency Metrics:")
        print(f"  Avg TTFT: {result.avg_ttft_ms:.2f}ms")
        print(f"  P50 TTFT: {result.p50_ttft_ms:.2f}ms")
        print(f"  P95 TTFT: {result.p95_ttft_ms:.2f}ms")
        print(f"  P99 TTFT: {result.p99_ttft_ms:.2f}ms")
        print(f"  Avg TPOT: {result.avg_tpot_ms:.2f}ms")
        print(f"\nThroughput Metrics:")
        print(f"  Avg Tokens/sec (per request): {result.avg_tokens_per_second:.2f}")
        print(f"  Total Tokens/sec: {result.total_tokens_per_second:.2f}")
        if result.avg_acceptance_rate > 0:
            print(f"\nSpeculative Decoding Metrics:")
            print(f"  Avg Acceptance Rate: {result.avg_acceptance_rate:.2%}")
        print(f"{'='*60}\n")


def load_prompts(prompts_file: str = None, num_prompts: int = 100) -> List[str]:
    """Load or generate prompts for benchmarking"""

    if prompts_file and os.path.exists(prompts_file):
        with open(prompts_file, 'r') as f:
            return [line.strip() for line in f if line.strip()][:num_prompts]

    # Default benchmark prompts
    default_prompts = [
        "Explain the concept of quantum computing in simple terms.",
        "Write a Python function to sort a list using quicksort.",
        "What are the main differences between REST and GraphQL APIs?",
        "Describe how neural networks learn through backpropagation.",
        "Explain the principles of object-oriented programming.",
        "What is the difference between supervised and unsupervised learning?",
        "Write a recursive function to calculate factorial in Python.",
        "Explain how DNS resolution works step by step.",
        "What are the SOLID principles in software engineering?",
        "Describe the CAP theorem in distributed systems.",
        "How does garbage collection work in modern programming languages?",
        "Explain the concept of containerization and Docker.",
        "What is the difference between processes and threads?",
        "Describe how HTTPS provides secure communication.",
        "Explain the concept of database normalization.",
        "What are microservices and their advantages?",
        "How does a load balancer distribute traffic?",
        "Explain the concept of eventual consistency.",
        "What is the difference between SQL and NoSQL databases?",
        "Describe the principles of clean code.",
    ]

    # Repeat prompts to reach desired count
    prompts = []
    while len(prompts) < num_prompts:
        prompts.extend(default_prompts)

    return prompts[:num_prompts]


def save_results(result: BenchmarkResult, output_path: str):
    """Save benchmark results to JSON file"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(asdict(result), f, indent=2, default=str)

    print(f"Results saved to: {output_path}")


async def main():
    parser = argparse.ArgumentParser(description='Speculative Decoding Benchmark')
    parser.add_argument('--url', default='http://localhost:8000', help='vLLM server URL')
    parser.add_argument('--model', default='mistralai/Mistral-7B-Instruct-v0.3', help='Model name')
    parser.add_argument('--num-prompts', type=int, default=100, help='Number of prompts')
    parser.add_argument('--max-tokens', type=int, default=256, help='Max output tokens')
    parser.add_argument('--temperature', type=float, default=0.7, help='Sampling temperature')
    parser.add_argument('--concurrency', type=int, default=1, help='Concurrent requests')
    parser.add_argument('--warmup', type=int, default=3, help='Warmup requests')
    parser.add_argument('--prompts-file', help='Path to prompts file')
    parser.add_argument('--output', default='results/benchmark_result.json', help='Output file')
    parser.add_argument('--track', type=int, help='Track number (1-5)')

    args = parser.parse_args()

    # Load prompts
    prompts = load_prompts(args.prompts_file, args.num_prompts)

    # Create benchmark client
    benchmark = SpeculativeBenchmark(
        base_url=args.url,
        model=args.model
    )

    # Run benchmark
    result = await benchmark.run_benchmark(
        prompts=prompts,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        concurrency=args.concurrency,
        warmup_requests=args.warmup
    )

    if result:
        benchmark.print_results(result)
        save_results(result, args.output)


if __name__ == "__main__":
    asyncio.run(main())
