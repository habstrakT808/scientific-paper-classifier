#!/usr/bin/env python3
"""
Script to generate Data Balancing Strategy visualization
Shows before/after balancing and weighted sampling strategy
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_data_balancing_visualization():
    """Create visualization of data balancing strategy"""
    
    # Data for visualization
    categories = ['Computer Science', 'Physics', 'Mathematics', 'Biology', 'Engineering']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D4A5A5']
    
    # Original balanced data (10,000 papers, 2,000 per category)
    original_counts = [2000, 2000, 2000, 2000, 2000]
    original_total = sum(original_counts)
    
    # Strong examples: 5 examples per category, each repeated 5 times = 25 per category
    strong_examples_per_category = 25
    strong_counts = [strong_examples_per_category] * 5
    strong_total = sum(strong_counts)
    
    # Final balanced data
    final_counts = [oc + sc for oc, sc in zip(original_counts, strong_counts)]
    final_total = sum(final_counts)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3, 
                         height_ratios=[1, 1], width_ratios=[1, 1, 1])
    
    # 1. Original Data Distribution (Before Balancing)
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(categories, original_counts, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Number of Papers', fontsize=12, fontweight='bold')
    ax1.set_title('Original Data Distribution\n(Before Adding Strong Examples)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_ylim(0, 2100)
    
    # Add value labels
    for bar, count in zip(bars1, original_counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 30,
                f'{count:,}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax1.text(0.5, 0.95, f'Total: {original_total:,} papers',
            transform=ax1.transAxes, ha='center', va='top',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#E3F2FD', alpha=0.7))
    
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 2. Strong Examples Added
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(categories, strong_counts, color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)
    ax2.set_ylabel('Number of Strong Examples', fontsize=12, fontweight='bold')
    ax2.set_title('Strong Category Examples Added\n(5 examples × 5 repetitions = 25 per category)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_ylim(0, 30)
    
    # Add value labels
    for bar, count in zip(bars2, strong_counts):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{count}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax2.text(0.5, 0.95, f'Total: {strong_total} examples',
            transform=ax2.transAxes, ha='center', va='top',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#FFF9C4', alpha=0.7))
    
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 3. Final Balanced Distribution (After Balancing)
    ax3 = fig.add_subplot(gs[0, 2])
    bars3 = ax3.bar(categories, final_counts, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Number of Papers', fontsize=12, fontweight='bold')
    ax3.set_title('Final Balanced Distribution\n(After Adding Strong Examples)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.set_ylim(0, 2100)
    
    # Add value labels
    for bar, count in zip(bars3, final_counts):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 30,
                f'{count:,}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax3.text(0.5, 0.95, f'Total: {final_total:,} papers',
            transform=ax3.transAxes, ha='center', va='top',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#E8F5E9', alpha=0.7))
    
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 4. Comparison: Before vs After (Grouped Bar Chart)
    ax4 = fig.add_subplot(gs[1, :2])
    x = np.arange(len(categories))
    width = 0.35
    
    bars_before = ax4.bar(x - width/2, original_counts, width, 
                          label='Original Data', color=colors, 
                          edgecolor='black', linewidth=1.5, alpha=0.7)
    bars_after = ax4.bar(x + width/2, final_counts, width,
                        label='After Balancing', color=colors,
                        edgecolor='black', linewidth=1.5)
    
    ax4.set_ylabel('Number of Papers', fontsize=13, fontweight='bold')
    ax4.set_title('Data Balancing Strategy: Before vs After Comparison', 
                 fontsize=14, fontweight='bold', pad=20)
    ax4.set_xticks(x)
    ax4.set_xticklabels(categories, fontsize=11)
    ax4.legend(fontsize=12, loc='upper left')
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    ax4.set_ylim(0, 2100)
    
    # Add value labels
    for bars in [bars_before, bars_after]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 30,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 5. Weighted Sampling Strategy (Text/Info Box)
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    
    strategy_text = """
    DATA BALANCING STRATEGY
    
    Step 1: Original Data
    • 10,000 realistic papers
    • 2,000 papers per category
    • Already balanced distribution
    
    Step 2: Add Strong Examples
    • 5 category-specific examples per category
    • Each example repeated 5 times
    • Total: 25 strong examples per category
    • Weight: 5x influence per example
    
    Step 3: Final Dataset
    • Total: 10,125 examples
    • Balanced: 2,025 per category
    • Class weighting: 'balanced' in RF
    
    Benefits:
    ✓ Eliminates synthetic bias
    ✓ Improves category recognition
    ✓ Better generalization
    ✓ Balanced class distribution
    """
    
    ax5.text(0.1, 0.95, strategy_text,
            transform=ax5.transAxes,
            fontsize=11, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#F5F5F5', 
                     alpha=0.9, edgecolor='#424242', linewidth=2))
    
    # Main title
    fig.suptitle('Data Balancing Strategy Visualization', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/data_balancing_strategy.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualization berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_data_balancing_visualization()

