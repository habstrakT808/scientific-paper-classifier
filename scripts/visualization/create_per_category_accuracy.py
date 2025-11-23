#!/usr/bin/env python3
"""
Script to generate Per-Category Accuracy Bar Chart
Shows accuracy for each category from simple_final_test.py results
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_per_category_accuracy_chart():
    """Create bar chart showing accuracy per category"""
    
    # Data from test results
    categories = ['Physics', 'Biology', 'Mathematics', 'Engineering', 'Computer Science']
    accuracies = [100.0, 100.0, 100.0, 100.0, 66.7]
    
    # Colors for each category
    colors = ['#2E86AB', '#06A77D', '#F18F01', '#A23B72', '#D4A5A5']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create bar chart
    bars = ax.bar(categories, accuracies, color=colors, edgecolor='black', linewidth=2, alpha=0.9)
    
    # Add value labels on top of bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
               f'{acc:.1f}%',
               ha='center', va='bottom',
               fontsize=13, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                        edgecolor='#424242', linewidth=1.5, alpha=0.9))
    
    # Set labels and title
    ax.set_xlabel('Category', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_title('Per-Category Accuracy Performance', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Set y-axis range
    ax.set_ylim(0, 110)
    
    # Add grid for readability
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    ax.set_axisbelow(True)
    
    # Add horizontal reference line at 100%
    ax.axhline(y=100, color='#66BB6A', linestyle='--', linewidth=2, alpha=0.6, label='Perfect Score (100%)')
    
    # Add horizontal reference line at 80%
    ax.axhline(y=80, color='#FFA726', linestyle='--', linewidth=1.5, alpha=0.4, label='Good Performance (80%)')
    
    # Highlight Computer Science (below 100%)
    cs_bar = bars[4]  # Computer Science is the 5th bar
    cs_bar.set_edgecolor('#D32F2F')
    cs_bar.set_linewidth(3)
    
    # Add annotation for Computer Science
    ax.annotate('Needs Improvement',
               xy=(4, 66.7), xytext=(4, 50),
               arrowprops=dict(arrowstyle='->', color='#D32F2F', lw=2),
               fontsize=11, fontweight='bold', color='#D32F2F',
               bbox=dict(boxstyle='round', facecolor='#FFEBEE', edgecolor='#D32F2F', linewidth=2, alpha=0.9))
    
    # Add legend
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    
    # Rotate x-axis labels
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # Add summary statistics
    avg_accuracy = np.mean(accuracies)
    perfect_categories = sum(1 for acc in accuracies if acc == 100.0)
    
    summary_text = f"Average Accuracy: {avg_accuracy:.1f}%  |  Perfect Categories: {perfect_categories}/5"
    
    ax.text(0.5, 0.02, summary_text,
           transform=ax.transAxes,
           ha='center', va='bottom',
           fontsize=12, fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='#E3F2FD', 
                    edgecolor='#1976D2', linewidth=2, alpha=0.9))
    
    # Improve layout
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/per_category_accuracy.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Chart berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_per_category_accuracy_chart()

