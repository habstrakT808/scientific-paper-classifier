#!/usr/bin/env python3
"""
Script to generate Bias Elimination Before/After Comparison visualization
Shows original model bias vs ultimate model balanced predictions
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_bias_elimination_comparison():
    """Create side-by-side comparison of bias elimination"""
    
    # Data for comparison
    categories = ['Computer Science', 'Physics', 'Mathematics', 'Biology', 'Engineering']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D4A5A5']
    
    # Original model predictions (with bias)
    # Engineering: 100%, others: 0%
    original_predictions = [0.0, 0.0, 0.0, 0.0, 100.0]
    
    # Ultimate model predictions (balanced)
    # Based on external test results: CS: 15.4%, Physics: 23.1%, Math: 15.4%, Bio: 15.4%, Eng: 30.8%
    ultimate_predictions = [15.4, 23.1, 15.4, 15.4, 30.8]
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # 1. Original Model (Before) - Bar Chart
    bars1 = ax1.bar(categories, original_predictions, color=colors, 
                   edgecolor='black', linewidth=2, alpha=0.8)
    ax1.set_ylabel('Prediction Percentage (%)', fontsize=13, fontweight='bold')
    ax1.set_title('Original Model\n(Before Bias Elimination)', 
                 fontsize=15, fontweight='bold', pad=20, color='#D32F2F')
    ax1.set_ylim(0, 110)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar, value in zip(bars1, original_predictions):
        if value > 0:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height - 5,
                    f'{value:.1f}%',
                    ha='center', va='top', fontsize=12, fontweight='bold', color='white')
        else:
            ax1.text(bar.get_x() + bar.get_width()/2., 2,
                    '0%',
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='#666666')
    
    # Add bias warning
    ax1.text(0.5, 0.95, 'WARNING: SEVERE BIAS DETECTED',
            transform=ax1.transAxes, ha='center', va='top',
            fontsize=14, fontweight='bold', color='#D32F2F',
            bbox=dict(boxstyle='round', facecolor='#FFEBEE', edgecolor='#D32F2F', linewidth=2))
    
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 2. Ultimate Model (After) - Bar Chart
    bars2 = ax2.bar(categories, ultimate_predictions, color=colors,
                   edgecolor='black', linewidth=2)
    ax2.set_ylabel('Prediction Percentage (%)', fontsize=13, fontweight='bold')
    ax2.set_title('Ultimate Model\n(After Bias Elimination)', 
                 fontsize=15, fontweight='bold', pad=20, color='#388E3C')
    ax2.set_ylim(0, 110)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar, value in zip(bars2, ultimate_predictions):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{value:.1f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add success indicator
    ax2.text(0.5, 0.95, 'SUCCESS: BIAS ELIMINATED',
            transform=ax2.transAxes, ha='center', va='top',
            fontsize=14, fontweight='bold', color='#388E3C',
            bbox=dict(boxstyle='round', facecolor='#E8F5E9', edgecolor='#388E3C', linewidth=2))
    
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # Main title
    fig.suptitle('Bias Elimination: Before vs After Comparison', 
                fontsize=18, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/bias_elimination_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualization berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_bias_elimination_comparison()

