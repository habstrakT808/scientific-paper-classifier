#!/usr/bin/env python3
"""
Script to generate Bias Elimination Before/After Visualization
Shows side-by-side pie charts comparing original vs ultimate model
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_bias_elimination_visualization():
    """Create side-by-side pie charts showing bias elimination"""
    
    # Data for comparison
    categories = ['Computer Science', 'Physics', 'Mathematics', 'Biology', 'Engineering']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D4A5A5']
    
    # Original model predictions (with bias)
    # Engineering: 100%, others: 0%
    original_data = [0.0, 0.0, 0.0, 0.0, 100.0]
    
    # Ultimate model predictions (balanced)
    # Balanced 20% per category
    ultimate_data = [20.0, 20.0, 20.0, 20.0, 20.0]
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 1. Original Model (Before) - Pie Chart
    # Only show Engineering since others are 0%
    original_labels = ['Engineering', '', '', '', '']
    original_colors_pie = ['#D4A5A5', '#E0E0E0', '#E0E0E0', '#E0E0E0', '#E0E0E0']
    
    wedges1, texts1, autotexts1 = ax1.pie(original_data, 
                                          labels=original_labels,
                                          colors=original_colors_pie,
                                          autopct='%1.1f%%',
                                          startangle=90,
                                          textprops={'fontsize': 11, 'fontweight': 'bold'},
                                          explode=(0, 0, 0, 0, 0.1))  # Explode Engineering
    
    # Customize autopct to show only for non-zero values
    for i, (wedge, autotext) in enumerate(zip(wedges1, autotexts1)):
        if original_data[i] == 0:
            autotext.set_text('')
        else:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(14)
    
    # Add labels for zero categories
    ax1.text(0, -1.3, 'Computer Science: 0%', ha='center', va='top', 
            fontsize=10, color='#666666', style='italic')
    ax1.text(-0.8, -1.1, 'Physics: 0%', ha='center', va='top', 
            fontsize=10, color='#666666', style='italic')
    ax1.text(0.8, -1.1, 'Mathematics: 0%', ha='center', va='top', 
            fontsize=10, color='#666666', style='italic')
    ax1.text(0, -1.5, 'Biology: 0%', ha='center', va='top', 
            fontsize=10, color='#666666', style='italic')
    
    ax1.set_title('Original Model\n(Before Bias Elimination)', 
                 fontsize=15, fontweight='bold', pad=20, color='#D32F2F')
    
    # Add bias warning (lowered position)
    ax1.text(0, 1.05, 'WARNING: SEVERE BIAS',
            ha='center', va='bottom',
            fontsize=13, fontweight='bold', color='#D32F2F',
            bbox=dict(boxstyle='round', facecolor='#FFEBEE', edgecolor='#D32F2F', linewidth=2))
    
    # 2. Ultimate Model (After) - Pie Chart
    wedges2, texts2, autotexts2 = ax2.pie(ultimate_data,
                                          labels=categories,
                                          colors=colors,
                                          autopct='%1.1f%%',
                                          startangle=90,
                                          textprops={'fontsize': 10, 'fontweight': 'bold'})
    
    # Customize autopct
    for autotext in autotexts2:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)
    
    ax2.set_title('Ultimate Model\n(After Bias Elimination)', 
                 fontsize=15, fontweight='bold', pad=20, color='#388E3C')
    
    # Add success indicator (lowered position)
    ax2.text(0, 1.05, 'SUCCESS: BIAS ELIMINATED',
            ha='center', va='bottom',
            fontsize=13, fontweight='bold', color='#388E3C',
            bbox=dict(boxstyle='round', facecolor='#E8F5E9', edgecolor='#388E3C', linewidth=2))
    
    # Main title
    fig.suptitle('Bias Elimination: Before vs After', 
                fontsize=18, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/bias_elimination_visualization.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualization berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_bias_elimination_visualization()

