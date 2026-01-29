#!/usr/bin/env python3
"""
Visualization utilities for Speculative Decoding Benchmark
Beyond the Model - Issue #4
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np


# Color scheme
COLORS = {
    'primary': '#00d4ff',
    'secondary': '#7c3aed',
    'accent_green': '#10b981',
    'accent_orange': '#f59e0b',
    'accent_red': '#ef4444',
    'text': '#ffffff',
    'text_gray': '#9ca3af',
    'bg_dark': '#0a0a0a',
    'card_bg': '#1a1a2e'
}


def plot_speculation_length(k_values: List[int], throughputs: List[float],
                           output_path: str = "plots/track2_speculation_length.png"):
    """Plot throughput vs speculation length (k)"""

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_dark'])

    # Plot line
    ax.plot(k_values, throughputs, 'o-', color=COLORS['primary'],
            linewidth=2, markersize=8)

    # Highlight optimal k
    optimal_idx = throughputs.index(max(throughputs))
    ax.scatter([k_values[optimal_idx]], [throughputs[optimal_idx]],
               s=200, color=COLORS['accent_green'], zorder=5,
               label=f'Optimal k={k_values[optimal_idx]}')

    # Style
    ax.set_xlabel('Speculation Length (k)', fontsize=12, color=COLORS['text'])
    ax.set_ylabel('Throughput (tokens/sec)', fontsize=12, color=COLORS['text'])
    ax.set_title('Track 2: Speculation Length Optimization', fontsize=14,
                 color=COLORS['text'], fontweight='bold')

    ax.tick_params(colors=COLORS['text_gray'])
    ax.spines['bottom'].set_color(COLORS['text_gray'])
    ax.spines['left'].set_color(COLORS['text_gray'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.legend(facecolor=COLORS['card_bg'], edgecolor=COLORS['text_gray'],
              labelcolor=COLORS['text'])
    ax.grid(True, alpha=0.2, color=COLORS['text_gray'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=COLORS['bg_dark'])
    plt.close()
    print(f"Saved: {output_path}")


def plot_concurrency_comparison(concurrency: List[int],
                                spec_tps: List[float],
                                base_tps: List[float],
                                output_path: str = "plots/track4_concurrency.png"):
    """Plot speculative vs baseline at different concurrency levels"""

    fig, ax = plt.subplots(figsize=(12, 6), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_dark'])

    x = np.arange(len(concurrency))
    width = 0.35

    bars1 = ax.bar(x - width/2, spec_tps, width, label='Speculative (k=5)',
                   color=COLORS['accent_green'], alpha=0.8)
    bars2 = ax.bar(x + width/2, base_tps, width, label='Baseline',
                   color=COLORS['text_gray'], alpha=0.8)

    # Add speedup labels
    for i, (s, b) in enumerate(zip(spec_tps, base_tps)):
        if b > 0:
            speedup = s / b
            ax.annotate(f'{speedup:.1f}x',
                        xy=(i, max(s, b) + 5),
                        ha='center', fontsize=9,
                        color=COLORS['accent_orange'])

    ax.set_xlabel('Concurrency', fontsize=12, color=COLORS['text'])
    ax.set_ylabel('Throughput (tokens/sec)', fontsize=12, color=COLORS['text'])
    ax.set_title('Track 4: Throughput vs Concurrency', fontsize=14,
                 color=COLORS['text'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(concurrency)

    ax.tick_params(colors=COLORS['text_gray'])
    ax.spines['bottom'].set_color(COLORS['text_gray'])
    ax.spines['left'].set_color(COLORS['text_gray'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.legend(facecolor=COLORS['card_bg'], edgecolor=COLORS['text_gray'],
              labelcolor=COLORS['text'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=COLORS['bg_dark'])
    plt.close()
    print(f"Saved: {output_path}")


def plot_acceptance_by_position(positions: List[int],
                                acceptance_rates: List[float],
                                output_path: str = "plots/track3_acceptance.png"):
    """Plot acceptance rate by token position"""

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_dark'])

    colors = [COLORS['accent_green'] if r > 0.75 else
              COLORS['accent_orange'] if r > 0.6 else
              COLORS['accent_red'] for r in acceptance_rates]

    bars = ax.bar(positions, [r * 100 for r in acceptance_rates],
                  color=colors, alpha=0.8)

    ax.axhline(y=75, color=COLORS['text_gray'], linestyle='--',
               alpha=0.5, label='75% threshold')

    ax.set_xlabel('Token Position in Speculation', fontsize=12, color=COLORS['text'])
    ax.set_ylabel('Acceptance Rate (%)', fontsize=12, color=COLORS['text'])
    ax.set_title('Track 3: Acceptance Rate by Position (k=7)', fontsize=14,
                 color=COLORS['text'], fontweight='bold')
    ax.set_ylim(0, 100)

    ax.tick_params(colors=COLORS['text_gray'])
    ax.spines['bottom'].set_color(COLORS['text_gray'])
    ax.spines['left'].set_color(COLORS['text_gray'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.legend(facecolor=COLORS['card_bg'], edgecolor=COLORS['text_gray'],
              labelcolor=COLORS['text'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=COLORS['bg_dark'])
    plt.close()
    print(f"Saved: {output_path}")


def plot_memory_breakdown(configs: List[str],
                          model_mem: List[float],
                          kv_mem: List[float],
                          draft_mem: List[float],
                          output_path: str = "plots/track5_memory.png"):
    """Plot memory breakdown for different configurations"""

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_dark'])

    x = np.arange(len(configs))
    width = 0.6

    ax.bar(x, model_mem, width, label='Model', color=COLORS['primary'], alpha=0.8)
    ax.bar(x, kv_mem, width, bottom=model_mem, label='KV Cache',
           color=COLORS['secondary'], alpha=0.8)
    ax.bar(x, draft_mem, width, bottom=[m + k for m, k in zip(model_mem, kv_mem)],
           label='Draft Model', color=COLORS['accent_orange'], alpha=0.8)

    ax.set_xlabel('Configuration', fontsize=12, color=COLORS['text'])
    ax.set_ylabel('Memory (GB)', fontsize=12, color=COLORS['text'])
    ax.set_title('Track 5: Memory Usage Breakdown', fontsize=14,
                 color=COLORS['text'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(configs)

    ax.tick_params(colors=COLORS['text_gray'])
    ax.spines['bottom'].set_color(COLORS['text_gray'])
    ax.spines['left'].set_color(COLORS['text_gray'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.legend(facecolor=COLORS['card_bg'], edgecolor=COLORS['text_gray'],
              labelcolor=COLORS['text'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=COLORS['bg_dark'])
    plt.close()
    print(f"Saved: {output_path}")


def plot_summary_dashboard(output_path: str = "plots/summary_dashboard.png"):
    """Create a summary dashboard with all key metrics"""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=COLORS['bg_dark'])
    fig.suptitle('Speculative Decoding Benchmark - Summary Dashboard',
                 fontsize=16, color=COLORS['text'], fontweight='bold', y=0.98)

    for ax in axes.flat:
        ax.set_facecolor(COLORS['bg_dark'])

    # Plot 1: Speculation Length (mock data)
    ax1 = axes[0, 0]
    k_vals = [1, 2, 3, 4, 5, 6, 7, 8, 10]
    tps = [80, 95, 110, 125, 140, 138, 132, 125, 110]
    ax1.plot(k_vals, tps, 'o-', color=COLORS['primary'], linewidth=2)
    ax1.scatter([5], [140], s=150, color=COLORS['accent_green'], zorder=5)
    ax1.set_title('Optimal k=5', color=COLORS['text'])
    ax1.set_xlabel('Speculation Length (k)', color=COLORS['text_gray'])
    ax1.set_ylabel('Throughput (tok/s)', color=COLORS['text_gray'])
    ax1.tick_params(colors=COLORS['text_gray'])

    # Plot 2: Speedup vs Concurrency (mock data)
    ax2 = axes[0, 1]
    conc = [1, 2, 4, 8, 16, 32]
    speedups = [2.5, 2.3, 2.0, 1.7, 1.4, 1.2]
    ax2.bar(range(len(conc)), speedups, color=COLORS['accent_green'], alpha=0.8)
    ax2.set_xticks(range(len(conc)))
    ax2.set_xticklabels(conc)
    ax2.set_title('Speedup vs Concurrency', color=COLORS['text'])
    ax2.set_xlabel('Concurrency', color=COLORS['text_gray'])
    ax2.set_ylabel('Speedup (x)', color=COLORS['text_gray'])
    ax2.axhline(y=1, color=COLORS['text_gray'], linestyle='--', alpha=0.5)
    ax2.tick_params(colors=COLORS['text_gray'])

    # Plot 3: Acceptance Rate by Position (mock data)
    ax3 = axes[1, 0]
    positions = [1, 2, 3, 4, 5, 6, 7]
    acceptance = [92, 88, 83, 78, 73, 68, 63]
    colors = [COLORS['accent_green'] if r > 75 else
              COLORS['accent_orange'] if r > 65 else
              COLORS['accent_red'] for r in acceptance]
    ax3.bar(positions, acceptance, color=colors, alpha=0.8)
    ax3.axhline(y=75, color=COLORS['text_gray'], linestyle='--', alpha=0.5)
    ax3.set_title('Acceptance Rate Decay', color=COLORS['text'])
    ax3.set_xlabel('Token Position', color=COLORS['text_gray'])
    ax3.set_ylabel('Acceptance (%)', color=COLORS['text_gray'])
    ax3.tick_params(colors=COLORS['text_gray'])

    # Plot 4: Memory (mock data)
    ax4 = axes[1, 1]
    configs = ['Baseline', 'k=3', 'k=5', 'k=7']
    model = [14, 14, 14, 14]
    kv = [2, 2, 2, 2]
    draft = [0, 2.5, 2.5, 2.5]
    buffer = [0, 0.1, 0.15, 0.2]

    x = np.arange(len(configs))
    ax4.bar(x, model, 0.5, label='Model', color=COLORS['primary'], alpha=0.8)
    ax4.bar(x, kv, 0.5, bottom=model, label='KV', color=COLORS['secondary'], alpha=0.8)
    ax4.bar(x, draft, 0.5, bottom=[m + k for m, k in zip(model, kv)],
            label='Draft', color=COLORS['accent_orange'], alpha=0.8)
    ax4.set_xticks(x)
    ax4.set_xticklabels(configs)
    ax4.set_title('Memory Overhead (~19%)', color=COLORS['text'])
    ax4.set_xlabel('Configuration', color=COLORS['text_gray'])
    ax4.set_ylabel('Memory (GB)', color=COLORS['text_gray'])
    ax4.legend(fontsize=8, facecolor=COLORS['card_bg'],
               edgecolor=COLORS['text_gray'], labelcolor=COLORS['text'])
    ax4.tick_params(colors=COLORS['text_gray'])

    # Style all subplots
    for ax in axes.flat:
        ax.spines['bottom'].set_color(COLORS['text_gray'])
        ax.spines['left'].set_color(COLORS['text_gray'])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=COLORS['bg_dark'])
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    import os
    os.makedirs("plots", exist_ok=True)
    plot_summary_dashboard()
    print("Sample plots generated!")
