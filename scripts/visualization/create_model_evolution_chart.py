#!/usr/bin/env python3
"""
Script to generate Model Evolution Performance Chart
Shows accuracy improvement from Phase 1-5
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_model_evolution_chart():
    """Create line chart showing model evolution performance"""
    
    # Data points for each phase
    phases = ['Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 'Phase 5']
    
    # Accuracy values - using average for Phase 1 (20-28% range)
    # Phase 1 shows range, so we'll use 24% as average or show the range
    accuracies = [24.0, 20.0, 57.1, 57.1, 92.3]
    
    # Phase descriptions
    phase_descriptions = [
        'Initial Model\n(20-28% range)',
        'Text-Only Model\n(20.0%)',
        'Realistic Model\n(57.1%)',
        'Advanced Model\n(57.1%)',
        'Ultimate Model\n(92.3%)'
    ]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot line chart
    line = ax.plot(phases, accuracies, marker='o', markersize=12, 
                   linewidth=3, color='#1976D2', markerfacecolor='#1976D2',
                   markeredgecolor='white', markeredgewidth=2.5,
                   label='Model Accuracy', zorder=3)
    
    # Add gradient fill under the line
    ax.fill_between(phases, accuracies, alpha=0.2, color='#1976D2', zorder=1)
    
    # Add value labels on each point
    for i, (phase, acc) in enumerate(zip(phases, accuracies)):
        # Add text label with value
        ax.text(i, acc + 3, f'{acc:.1f}%',
               ha='center', va='bottom',
               fontsize=12, fontweight='bold', color='#1976D2',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                        edgecolor='#1976D2', linewidth=2, alpha=0.9),
               zorder=4)
        
        # Add phase description below
        ax.text(i, -5, phase_descriptions[i],
               ha='center', va='top',
               fontsize=10, color='#424242',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5F5F5', 
                        edgecolor='#BDBDBD', alpha=0.7),
               zorder=2)
    
    # Add improvement annotations
    # Phase 1 to Phase 2 (decrease)
    ax.annotate('', xy=(1, 20), xytext=(0, 24),
               arrowprops=dict(arrowstyle='->', color='#D32F2F', lw=2, alpha=0.6))
    ax.text(0.5, 22, '-4.0%',
           ha='center', va='center',
           fontsize=9, color='#D32F2F', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFEBEE', alpha=0.8))
    
    # Phase 2 to Phase 3 (major improvement)
    ax.annotate('', xy=(2, 57.1), xytext=(1, 20),
               arrowprops=dict(arrowstyle='->', color='#388E3C', lw=2.5, alpha=0.7))
    ax.text(1.5, 38.5, '+37.1%',
           ha='center', va='center',
           fontsize=10, color='#388E3C', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9', alpha=0.9))
    
    # Phase 4 to Phase 5 (major improvement)
    ax.annotate('', xy=(4, 92.3), xytext=(3, 57.1),
               arrowprops=dict(arrowstyle='->', color='#388E3C', lw=2.5, alpha=0.7))
    ax.text(3.5, 74.7, '+35.2%',
           ha='center', va='center',
           fontsize=10, color='#388E3C', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9', alpha=0.9))
    
    # Set labels and title
    ax.set_xlabel('Development Phase', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_title('Model Evolution Performance: Accuracy Improvement Across Development Phases',
                fontsize=16, fontweight='bold', pad=25)
    
    # Set y-axis range
    ax.set_ylim(-10, 100)
    ax.set_xlim(-0.3, 4.3)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
    ax.set_axisbelow(True)
    
    # Add horizontal reference lines
    ax.axhline(y=50, color='#FFA726', linestyle='--', linewidth=1, alpha=0.5, label='50% Baseline')
    ax.axhline(y=90, color='#66BB6A', linestyle='--', linewidth=1, alpha=0.5, label='90% Target')
    
    # Add legend
    ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
    
    # Add summary statistics box
    total_improvement = accuracies[-1] - accuracies[0]
    improvement_pct = (accuracies[-1] / accuracies[0] - 1) * 100
    
    stats_text = f"Total Improvement: {total_improvement:.1f}% ({improvement_pct:.0f}% increase)\n" \
                f"Final Accuracy: {accuracies[-1]:.1f}%"
    
    ax.text(0.98, 0.02, stats_text,
           transform=ax.transAxes,
           ha='right', va='bottom',
           fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='#E3F2FD', 
                    edgecolor='#1976D2', linewidth=2, alpha=0.9))
    
    # Improve layout
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/model_evolution_performance.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Chart berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_model_evolution_chart()

