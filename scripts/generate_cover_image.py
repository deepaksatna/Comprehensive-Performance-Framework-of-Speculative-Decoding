#!/usr/bin/env python3
"""
Generate cover image for Speculative Decoding Benchmark - Newsletter Style
Beyond the Model - Issue #4
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np
import os


def create_speculative_decoding_cover():
    """Create cover image for Speculative Decoding Benchmark"""

    fig, ax = plt.subplots(1, 1, figsize=(16, 9), facecolor='#0a0a0a')
    ax.set_facecolor('#0a0a0a')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')

    # Colors
    primary_blue = '#00d4ff'
    secondary_purple = '#7c3aed'
    accent_green = '#10b981'
    accent_orange = '#f59e0b'
    accent_red = '#ef4444'
    text_white = '#ffffff'
    text_gray = '#9ca3af'
    card_bg = '#1a1a2e'

    # Background gradient effect
    for i in range(40):
        alpha = 0.015 * (1 - i/40)
        circle = Circle((8, 5), 2 + i*0.2, fill=True,
                        facecolor=primary_blue, alpha=alpha)
        ax.add_patch(circle)

    # Grid
    for x in np.arange(0, 17, 1):
        ax.axvline(x=x, color='#1f2937', linewidth=0.3, alpha=0.3)
    for y in np.arange(0, 10, 1):
        ax.axhline(y=y, color='#1f2937', linewidth=0.3, alpha=0.3)

    # Three metric boxes - key findings
    metrics = [
        {'name': 'Peak\nSpeedup', 'x': 1.5, 'color': accent_green, 'value': '2.5x', 'unit': 'faster', 'desc': 'vs Baseline'},
        {'name': 'Optimal\nk Value', 'x': 6, 'color': accent_orange, 'value': 'k=5', 'unit': 'tokens', 'desc': 'Speculation Length'},
        {'name': 'Memory\nOverhead', 'x': 10.5, 'color': primary_blue, 'value': '+19%', 'unit': 'VRAM', 'desc': '~3GB for Draft'},
    ]

    for m in metrics:
        # Box
        box = FancyBboxPatch((m['x'], 4.5), 3.5, 3.2,
                             boxstyle="round,pad=0.05,rounding_size=0.2",
                             facecolor=card_bg, edgecolor=m['color'],
                             linewidth=3, alpha=0.9)
        ax.add_patch(box)

        # Metric name
        ax.text(m['x'] + 1.75, 7.1, m['name'], fontsize=14, color=m['color'],
                ha='center', va='center', fontweight='bold', linespacing=1.1)

        # Value
        ax.text(m['x'] + 1.75, 5.9, m['value'], fontsize=28, color=text_white,
                ha='center', va='center', fontweight='bold', fontfamily='monospace')

        # Unit
        ax.text(m['x'] + 1.75, 5.2, m['unit'], fontsize=11, color=text_gray,
                ha='center', va='center')

        # Description
        ax.text(m['x'] + 1.75, 4.75, m['desc'], fontsize=9, color=text_gray,
                ha='center', va='center', fontfamily='monospace')

    # Speculative Decoding diagram on the right
    # Draft model box
    draft_box = FancyBboxPatch((14.1, 6.8), 1.5, 0.6,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor=accent_orange, edgecolor='white',
                                linewidth=1, alpha=0.8)
    ax.add_patch(draft_box)
    ax.text(14.85, 7.1, 'Draft', fontsize=8, color='white', ha='center', va='center', fontweight='bold')

    # Target model box
    target_box = FancyBboxPatch((14.1, 5.8), 1.5, 0.6,
                                 boxstyle="round,pad=0.02,rounding_size=0.1",
                                 facecolor=secondary_purple, edgecolor='white',
                                 linewidth=1, alpha=0.8)
    ax.add_patch(target_box)
    ax.text(14.85, 6.1, 'Target', fontsize=8, color='white', ha='center', va='center', fontweight='bold')

    # Token boxes (speculated)
    token_colors = [accent_green, accent_green, accent_green, accent_orange, accent_red]
    for i, color in enumerate(token_colors):
        x_pos = 14.2 + i * 0.28
        token = FancyBboxPatch((x_pos, 5.0), 0.22, 0.5,
                                boxstyle="round,pad=0.01,rounding_size=0.05",
                                facecolor=color, edgecolor='white',
                                linewidth=0.5, alpha=0.7)
        ax.add_patch(token)

    # Arrow from draft to tokens
    ax.annotate('', xy=(14.85, 5.5), xytext=(14.85, 6.8),
               arrowprops=dict(arrowstyle='->', color='white', lw=1, alpha=0.7))

    # Labels
    ax.text(14.85, 4.6, 'Accept', fontsize=7, color=accent_green, ha='center')
    ax.text(15.05, 4.6, '/', fontsize=7, color=text_gray, ha='center')
    ax.text(15.25, 4.6, 'Reject', fontsize=7, color=accent_red, ha='center')

    ax.text(14.85, 4.2, 'k=5 tokens', fontsize=8, color=text_gray, ha='center', fontfamily='monospace')

    # Issue/Series label
    ax.text(0.5, 8.5, 'ISSUE #4', fontsize=12, color=primary_blue,
            fontweight='bold', fontfamily='monospace')

    # Newsletter name
    ax.text(0.5, 8.0, 'BEYOND THE MODEL', fontsize=13, color=text_gray,
            fontweight='bold')

    # Main title
    ax.text(8, 2.3, 'Speculative Decoding Deep Dive', fontsize=38, color=text_white,
            ha='center', va='center', fontweight='bold')

    # Subtitle
    ax.text(8, 1.5, '2-3x Faster LLM Inference with Draft-and-Verify Architecture', fontsize=16,
            color=text_gray, ha='center', va='center', style='italic')

    # Bottom line
    ax.plot([2, 14], [0.8, 0.8], color=primary_blue, lw=2, alpha=0.5)

    # Tags
    tags = ['vLLM', 'Mistral-7B', 'TinyLlama', 'Nsys', 'A10 GPU']
    tag_x = 2.5
    for tag in tags:
        tag_width = len(tag) * 0.15 + 0.4
        tag_box = FancyBboxPatch((tag_x, 0.2), tag_width, 0.45,
                                  boxstyle="round,pad=0.02,rounding_size=0.1",
                                  facecolor=card_bg, edgecolor=text_gray,
                                  linewidth=1, alpha=0.7)
        ax.add_patch(tag_box)
        ax.text(tag_x + tag_width/2, 0.42, tag, fontsize=9,
                color=text_gray, ha='center', va='center', fontfamily='monospace')
        tag_x += tag_width + 0.3

    # Corner accents
    ax.plot([0, 0.5], [8.9, 8.9], color=primary_blue, lw=3)
    ax.plot([0, 0], [8.9, 8.4], color=primary_blue, lw=3)
    ax.plot([15.5, 16], [8.9, 8.9], color=primary_blue, lw=3)
    ax.plot([16, 16], [8.9, 8.4], color=primary_blue, lw=3)

    # Save
    plt.tight_layout()

    # Create output directory if it doesn't exist
    os.makedirs('../results', exist_ok=True)

    plt.savefig('../results/speculative_decoding_cover.png',
                dpi=150, facecolor='#0a0a0a', edgecolor='none',
                bbox_inches='tight', pad_inches=0.1)
    plt.savefig('../results/speculative_decoding_cover_highres.png',
                dpi=300, facecolor='#0a0a0a', edgecolor='none',
                bbox_inches='tight', pad_inches=0.1)
    print("Speculative Decoding cover saved to results/speculative_decoding_cover.png")

    plt.close()


def create_speculative_diagram():
    """Create a detailed speculative decoding explanation diagram"""

    fig, ax = plt.subplots(1, 1, figsize=(14, 8), facecolor='#0a0a0a')
    ax.set_facecolor('#0a0a0a')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Colors
    primary_blue = '#00d4ff'
    secondary_purple = '#7c3aed'
    accent_green = '#10b981'
    accent_orange = '#f59e0b'
    accent_red = '#ef4444'
    text_white = '#ffffff'
    text_gray = '#9ca3af'
    card_bg = '#1a1a2e'

    # Title
    ax.text(7, 7.5, 'How Speculative Decoding Works', fontsize=20, color=text_white,
            ha='center', va='center', fontweight='bold')

    # ---- BASELINE (top) ----
    ax.text(1, 6.5, 'Standard Decoding:', fontsize=12, color=text_gray, fontweight='bold')

    # Standard tokens (sequential)
    for i in range(5):
        x = 1.5 + i * 2.2
        # Token box
        box = FancyBboxPatch((x, 5.8), 1.2, 0.5,
                             boxstyle="round,pad=0.02,rounding_size=0.1",
                             facecolor=secondary_purple, edgecolor='white',
                             linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(x + 0.6, 6.05, f'T{i+1}', fontsize=10, color='white', ha='center', va='center')

        # Time label
        ax.text(x + 0.6, 5.5, '~50ms', fontsize=8, color=text_gray, ha='center')

        # Arrow to next
        if i < 4:
            ax.annotate('', xy=(x + 1.4, 6.05), xytext=(x + 1.2, 6.05),
                       arrowprops=dict(arrowstyle='->', color=text_gray, lw=1))

    ax.text(12.5, 6.0, '= 250ms', fontsize=11, color=accent_red, fontweight='bold')

    # ---- SPECULATIVE (bottom) ----
    ax.text(1, 4.5, 'Speculative Decoding:', fontsize=12, color=accent_green, fontweight='bold')

    # Draft model generates 5 tokens quickly
    draft_box = FancyBboxPatch((1.5, 3.3), 5, 0.8,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor=card_bg, edgecolor=accent_orange,
                                linewidth=2, alpha=0.9)
    ax.add_patch(draft_box)
    ax.text(4, 3.9, 'Draft Model: Generate k=5 tokens', fontsize=10, color=accent_orange, ha='center')
    ax.text(4, 3.5, '~10ms total', fontsize=9, color=text_gray, ha='center')

    # Draft tokens
    for i in range(5):
        x = 1.8 + i * 0.9
        token = FancyBboxPatch((x, 2.5), 0.7, 0.5,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor=accent_orange, edgecolor='white',
                                linewidth=1, alpha=0.7)
        ax.add_patch(token)
        ax.text(x + 0.35, 2.75, f'd{i+1}', fontsize=9, color='white', ha='center', va='center')

    # Arrow to verification
    ax.annotate('', xy=(7.5, 2.75), xytext=(6.5, 2.75),
               arrowprops=dict(arrowstyle='->', color=text_white, lw=2))

    # Target model verifies in parallel
    verify_box = FancyBboxPatch((7.5, 2.3), 5, 0.8,
                                 boxstyle="round,pad=0.02,rounding_size=0.1",
                                 facecolor=card_bg, edgecolor=secondary_purple,
                                 linewidth=2, alpha=0.9)
    ax.add_patch(verify_box)
    ax.text(10, 2.9, 'Target Model: Verify in parallel', fontsize=10, color=secondary_purple, ha='center')
    ax.text(10, 2.5, '~60ms (single forward)', fontsize=9, color=text_gray, ha='center')

    # Verified tokens with accept/reject
    token_status = [accent_green, accent_green, accent_green, accent_green, accent_red]
    for i, color in enumerate(token_status):
        x = 7.8 + i * 0.9
        token = FancyBboxPatch((x, 1.3), 0.7, 0.5,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor=color, edgecolor='white',
                                linewidth=1, alpha=0.8)
        ax.add_patch(token)
        status = '✓' if color == accent_green else '✗'
        ax.text(x + 0.35, 1.55, status, fontsize=12, color='white', ha='center', va='center')

    ax.text(12.5, 1.55, '= 70ms', fontsize=11, color=accent_green, fontweight='bold')

    # Speedup calculation
    ax.text(7, 0.6, '4 tokens in 70ms vs 200ms = 2.9x speedup!', fontsize=14,
            color=accent_green, ha='center', fontweight='bold')

    # Legend
    ax.text(1, 0.2, 'Legend:', fontsize=9, color=text_gray)
    legend_items = [
        (accent_green, '✓ Accepted'),
        (accent_red, '✗ Rejected'),
        (accent_orange, 'Draft'),
        (secondary_purple, 'Target')
    ]
    x_pos = 2.5
    for color, label in legend_items:
        box = FancyBboxPatch((x_pos, 0.1), 0.3, 0.3,
                             boxstyle="round,pad=0.02,rounding_size=0.05",
                             facecolor=color, edgecolor='white',
                             linewidth=0.5, alpha=0.8)
        ax.add_patch(box)
        ax.text(x_pos + 0.5, 0.25, label, fontsize=8, color=text_gray, va='center')
        x_pos += 2.5

    plt.tight_layout()

    os.makedirs('../results', exist_ok=True)
    plt.savefig('../results/speculative_decoding_diagram.png',
                dpi=150, facecolor='#0a0a0a', edgecolor='none',
                bbox_inches='tight', pad_inches=0.1)
    print("Speculative Decoding diagram saved to results/speculative_decoding_diagram.png")

    plt.close()


if __name__ == "__main__":
    print("Generating Speculative Decoding cover image...")
    create_speculative_decoding_cover()
    print("\nGenerating Speculative Decoding explanation diagram...")
    create_speculative_diagram()
    print("\nDone!")
