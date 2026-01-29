#!/usr/bin/env python3
"""
Speculative Decoding Benchmark Plots
Beyond the Model - Issue #4

Generates plots for speculative decoding benchmark results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib.patches as mpatches

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

# Define colors
COLORS = {
    'baseline': '#3498db',      # Blue
    'speculative': '#e74c3c',   # Red
    'improvement': '#2ecc71',   # Green
    'gpu1': '#9b59b6',          # Purple
    'gpu2': '#f39c12',          # Orange
    'gpu4': '#1abc9c',          # Teal
}


def load_csv_data(filepath):
    """Load CSV benchmark data"""
    df = pd.read_csv(filepath)
    return df


def plot_baseline_vs_speculative(results_dir, plots_dir):
    """
    Plot 1: Baseline vs Speculative Decoding Comparison
    Shows throughput comparison between baseline and speculative decoding
    """
    # Load data
    baseline_file = results_dir / "benchmark_baseline_vicuna_20260128_230001.csv"
    speculative_file = results_dir / "benchmark_speculative_20260128_225552.csv"

    baseline_df = load_csv_data(baseline_file)
    speculative_df = load_csv_data(speculative_file)

    # Calculate metrics
    baseline_avg_tps = baseline_df['tokens_per_second'].mean()
    speculative_avg_tps = speculative_df['tokens_per_second'].mean()

    baseline_total_tokens = baseline_df['tokens'].sum()
    baseline_total_time = baseline_df['time_seconds'].sum()
    speculative_total_tokens = speculative_df['tokens'].sum()
    speculative_total_time = speculative_df['time_seconds'].sum()

    baseline_overall_tps = baseline_total_tokens / baseline_total_time
    speculative_overall_tps = speculative_total_tokens / speculative_total_time

    improvement = ((speculative_overall_tps - baseline_overall_tps) / baseline_overall_tps) * 100

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1a: Bar chart comparison
    ax1 = axes[0]
    configs = ['Baseline\n(Vicuna-7B)', 'Speculative\n(+ llama-68m)']
    throughputs = [baseline_overall_tps, speculative_overall_tps]
    colors = [COLORS['baseline'], COLORS['speculative']]

    bars = ax1.bar(configs, throughputs, color=colors, edgecolor='black', linewidth=1.2, width=0.6)

    # Add value labels on bars
    for bar, val in zip(bars, throughputs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.2f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    # Add improvement annotation
    ax1.annotate(f'+{improvement:.1f}%',
                xy=(1, speculative_overall_tps),
                xytext=(1.3, (baseline_overall_tps + speculative_overall_tps) / 2),
                fontsize=16, fontweight='bold', color=COLORS['improvement'],
                arrowprops=dict(arrowstyle='->', color=COLORS['improvement'], lw=2))

    ax1.set_ylabel('Throughput (tokens/second)', fontsize=12, fontweight='bold')
    ax1.set_title('Speculative Decoding Throughput Comparison\n(1 GPU - NVIDIA A10)',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.set_ylim(0, max(throughputs) * 1.25)
    ax1.axhline(y=baseline_overall_tps, color=COLORS['baseline'], linestyle='--', alpha=0.5, label='Baseline')

    # Plot 1b: Latency comparison
    ax2 = axes[1]
    baseline_avg_latency = baseline_df['time_seconds'].mean()
    speculative_avg_latency = speculative_df['time_seconds'].mean()

    latencies = [baseline_avg_latency, speculative_avg_latency]
    latency_improvement = ((baseline_avg_latency - speculative_avg_latency) / baseline_avg_latency) * 100

    bars2 = ax2.bar(configs, latencies, color=colors, edgecolor='black', linewidth=1.2, width=0.6)

    for bar, val in zip(bars2, latencies):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.2f}s', ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax2.annotate(f'-{latency_improvement:.1f}%',
                xy=(1, speculative_avg_latency),
                xytext=(1.3, (baseline_avg_latency + speculative_avg_latency) / 2),
                fontsize=16, fontweight='bold', color=COLORS['improvement'],
                arrowprops=dict(arrowstyle='->', color=COLORS['improvement'], lw=2))

    ax2.set_ylabel('Average Latency (seconds)', fontsize=12, fontweight='bold')
    ax2.set_title('Speculative Decoding Latency Reduction\n(1 GPU - NVIDIA A10)',
                  fontsize=14, fontweight='bold', pad=15)
    ax2.set_ylim(0, max(latencies) * 1.25)

    plt.tight_layout()

    # Save
    output_path = plots_dir / "speculative_decoding_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")

    return baseline_overall_tps, speculative_overall_tps, improvement


def plot_gpu_scaling_speculative(plots_dir):
    """
    Plot 2: GPU Scaling with Speculative Decoding
    Compares baseline vs speculative across 1, 2, 4 GPUs
    """
    # Data from comprehensive benchmark report
    gpu_configs = ['1 GPU', '2 GPUs\n(TP=2)', '4 GPUs\n(TP=4)']
    baseline_tps = [26.15, 37.64, 49.03]
    speculative_tps = [29.76, 44.15, 53.25]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 2a: Grouped bar chart
    ax1 = axes[0]
    x = np.arange(len(gpu_configs))
    width = 0.35

    bars1 = ax1.bar(x - width/2, baseline_tps, width, label='Baseline',
                    color=COLORS['baseline'], edgecolor='black', linewidth=1.2)
    bars2 = ax1.bar(x + width/2, speculative_tps, width, label='Speculative Decoding',
                    color=COLORS['speculative'], edgecolor='black', linewidth=1.2)

    # Add value labels
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax1.set_ylabel('Throughput (tokens/second)', fontsize=12, fontweight='bold')
    ax1.set_title('GPU Scaling: Baseline vs Speculative Decoding\n(Vicuna-7B + llama-68m on NVIDIA A10)',
                  fontsize=13, fontweight='bold', pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gpu_configs)
    ax1.legend(loc='upper left', fontsize=11)
    ax1.set_ylim(0, 65)

    # Plot 2b: Improvement percentage
    ax2 = axes[1]
    improvements = [(s - b) / b * 100 for b, s in zip(baseline_tps, speculative_tps)]

    bars3 = ax2.bar(gpu_configs, improvements, color=COLORS['improvement'],
                    edgecolor='black', linewidth=1.2, width=0.5)

    for bar, val in zip(bars3, improvements):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'+{val:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

    ax2.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Speculative Decoding Improvement by GPU Count\n(% over Baseline)',
                  fontsize=13, fontweight='bold', pad=15)
    ax2.set_ylim(0, 25)
    ax2.axhline(y=np.mean(improvements), color='red', linestyle='--', alpha=0.7,
                label=f'Average: +{np.mean(improvements):.1f}%')
    ax2.legend(loc='upper right', fontsize=10)

    plt.tight_layout()

    output_path = plots_dir / "speculative_gpu_scaling.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def plot_per_request_analysis(results_dir, plots_dir):
    """
    Plot 3: Per-request throughput distribution
    """
    baseline_file = results_dir / "benchmark_baseline_vicuna_20260128_230001.csv"
    speculative_file = results_dir / "benchmark_speculative_20260128_225552.csv"

    baseline_df = load_csv_data(baseline_file)
    speculative_df = load_csv_data(speculative_file)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 3a: Line plot of per-request throughput
    ax1 = axes[0]

    # Filter for requests with significant token count (>10)
    baseline_significant = baseline_df[baseline_df['tokens'] > 10]
    speculative_significant = speculative_df[speculative_df['tokens'] > 10]

    ax1.plot(baseline_significant['request'], baseline_significant['tokens_per_second'],
             'o-', color=COLORS['baseline'], linewidth=2, markersize=8, label='Baseline')
    ax1.plot(speculative_significant['request'], speculative_significant['tokens_per_second'],
             's-', color=COLORS['speculative'], linewidth=2, markersize=8, label='Speculative')

    ax1.set_xlabel('Request Number', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Throughput (tokens/second)', fontsize=12, fontweight='bold')
    ax1.set_title('Per-Request Throughput Comparison\n(Requests with >10 tokens)',
                  fontsize=13, fontweight='bold', pad=15)
    ax1.legend(loc='lower right', fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot 3b: Box plot distribution
    ax2 = axes[1]

    baseline_tps = baseline_significant['tokens_per_second'].values
    speculative_tps = speculative_significant['tokens_per_second'].values

    bp = ax2.boxplot([baseline_tps, speculative_tps],
                     labels=['Baseline', 'Speculative'],
                     patch_artist=True,
                     widths=0.5)

    bp['boxes'][0].set_facecolor(COLORS['baseline'])
    bp['boxes'][1].set_facecolor(COLORS['speculative'])

    for box in bp['boxes']:
        box.set_edgecolor('black')
        box.set_linewidth(1.5)

    ax2.set_ylabel('Throughput (tokens/second)', fontsize=12, fontweight='bold')
    ax2.set_title('Throughput Distribution\n(Requests with >10 tokens)',
                  fontsize=13, fontweight='bold', pad=15)

    # Add mean markers
    means = [np.mean(baseline_tps), np.mean(speculative_tps)]
    ax2.scatter([1, 2], means, color='red', marker='D', s=100, zorder=5, label='Mean')
    for i, mean in enumerate(means):
        ax2.annotate(f'{mean:.1f}', (i+1, mean), xytext=(10, 5),
                    textcoords='offset points', fontsize=11, fontweight='bold')
    ax2.legend(loc='upper right')

    plt.tight_layout()

    output_path = plots_dir / "speculative_per_request_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def plot_comprehensive_summary(plots_dir):
    """
    Plot 4: Comprehensive Summary - Single Figure
    """
    # Data
    gpu_configs = ['1 GPU', '2 GPUs', '4 GPUs']
    baseline_tps = [26.15, 37.64, 49.03]
    speculative_tps = [29.76, 44.15, 53.25]
    improvements = [(s - b) / b * 100 for b, s in zip(baseline_tps, speculative_tps)]

    # Scaling efficiency
    baseline_scaling = [1.00, 1.44, 1.88]
    speculative_scaling = [1.00, 1.48, 1.79]

    fig = plt.figure(figsize=(16, 10))

    # Create gridspec for layout
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)

    # Plot 1: Throughput comparison
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(gpu_configs))
    width = 0.35

    bars1 = ax1.bar(x - width/2, baseline_tps, width, label='Baseline',
                    color=COLORS['baseline'], edgecolor='black', linewidth=1)
    bars2 = ax1.bar(x + width/2, speculative_tps, width, label='Speculative',
                    color=COLORS['speculative'], edgecolor='black', linewidth=1)

    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax1.set_ylabel('Throughput (tok/s)', fontsize=11, fontweight='bold')
    ax1.set_title('Throughput by GPU Configuration', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(gpu_configs)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.set_ylim(0, 65)

    # Plot 2: Improvement %
    ax2 = fig.add_subplot(gs[0, 1])
    bars3 = ax2.bar(gpu_configs, improvements, color=COLORS['improvement'],
                    edgecolor='black', linewidth=1, width=0.5)
    for bar, val in zip(bars3, improvements):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'+{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax2.set_ylabel('Improvement (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Speculative Decoding Improvement', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 25)
    ax2.axhline(y=np.mean(improvements), color='red', linestyle='--', alpha=0.7)

    # Plot 3: GPU Scaling Efficiency
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(gpu_configs, baseline_scaling, 'o-', color=COLORS['baseline'],
             linewidth=2.5, markersize=10, label='Baseline')
    ax3.plot(gpu_configs, speculative_scaling, 's-', color=COLORS['speculative'],
             linewidth=2.5, markersize=10, label='Speculative')
    ax3.plot(gpu_configs, [1, 2, 4], '--', color='gray', linewidth=1.5,
             label='Linear (ideal)', alpha=0.7)

    ax3.set_ylabel('Speedup (x)', fontsize=11, fontweight='bold')
    ax3.set_title('GPU Scaling Efficiency', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.set_ylim(0, 4.5)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Summary Table
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')

    table_data = [
        ['Configuration', 'Baseline', 'Speculative', 'Improvement'],
        ['1 GPU', '26.15 tok/s', '29.76 tok/s', '+13.8%'],
        ['2 GPUs (TP=2)', '37.64 tok/s', '44.15 tok/s', '+17.3%'],
        ['4 GPUs (TP=4)', '49.03 tok/s', '53.25 tok/s', '+8.6%'],
        ['', '', '', ''],
        ['Model', 'Vicuna-7B-v1.5', '', ''],
        ['Draft Model', 'llama-68m', '', ''],
        ['Spec. Tokens', '5', '', ''],
        ['Hardware', 'NVIDIA A10 (24GB)', '', ''],
    ]

    table = ax4.table(cellText=table_data, loc='center', cellLoc='center',
                      colWidths=[0.3, 0.25, 0.25, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#2c3e50')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Style data rows
    for i in range(1, 4):
        table[(i, 3)].set_text_props(color=COLORS['improvement'], fontweight='bold')

    ax4.set_title('Benchmark Summary', fontsize=12, fontweight='bold', pad=20)

    # Main title
    fig.suptitle('Speculative Decoding Benchmark Results\nVicuna-7B + llama-68m on OCI OKE (NVIDIA A10)',
                 fontsize=16, fontweight='bold', y=0.98)

    output_path = plots_dir / "speculative_decoding_summary.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    # Setup paths
    project_dir = Path(__file__).parent.parent
    results_dir = project_dir / "results"
    plots_dir = project_dir / "plots"

    # Create plots directory if not exists
    plots_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("Generating Speculative Decoding Benchmark Plots")
    print("=" * 60)
    print()

    # Generate plots
    print("1. Generating baseline vs speculative comparison...")
    baseline_tps, spec_tps, improvement = plot_baseline_vs_speculative(results_dir, plots_dir)
    print(f"   Baseline: {baseline_tps:.2f} tok/s")
    print(f"   Speculative: {spec_tps:.2f} tok/s")
    print(f"   Improvement: +{improvement:.1f}%")
    print()

    print("2. Generating GPU scaling comparison...")
    plot_gpu_scaling_speculative(plots_dir)
    print()

    print("3. Generating per-request analysis...")
    plot_per_request_analysis(results_dir, plots_dir)
    print()

    print("4. Generating comprehensive summary...")
    plot_comprehensive_summary(plots_dir)
    print()

    print("=" * 60)
    print("All plots generated successfully!")
    print(f"Output directory: {plots_dir}")
    print("=" * 60)

    # List generated files
    print("\nGenerated files:")
    for f in sorted(plots_dir.glob("speculative_*.png")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
