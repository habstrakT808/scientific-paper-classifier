#!/usr/bin/env python3
"""
Script to generate Model Performance Evolution chart
Shows progression from 20% → 57% → 92% accuracy
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_model_performance_evolution():
    """Create chart showing model performance evolution"""
    
    # Data points for progression
    phases = ['Initial\nModel', 'Improved\nModel', 'Ultimate\nModel']
    accuracies = [20, 57, 92]
    
    # Phase descriptions
    phase_details = [
        'Baseline\n(20%)',
        'Realistic Data\n(57%)',
        'Bias Elimination\n(92%)'
    ]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot line chart with markers
    line = ax.plot(phases, accuracies, marker='o', markersize=16, 
                   linewidth=4, color='#1976D2', markerfacecolor='#1976D2',
                   markeredgecolor='white', markeredgewidth=3,
                   label='Model Accuracy', zorder=3)
    
    # Add gradient fill under the line
    ax.fill_between(phases, accuracies, alpha=0.2, color='#1976D2', zorder=1)
    
    # Add value labels on each point
    for i, (phase, acc, detail) in enumerate(zip(phases, accuracies, phase_details)):
        # Add text label with value
        ax.text(i, acc + 4, f'{acc}%',
               ha='center', va='bottom',
               fontsize=14, fontweight='bold', color='#1976D2',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                        edgecolor='#1976D2', linewidth=2.5, alpha=0.95),
               zorder=4)
        
        # Add phase detail below
        ax.text(i, -5, detail,
               ha='center', va='top',
               fontsize=11, color='#424242',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5F5F5', 
                        edgecolor='#BDBDBD', alpha=0.8),
               zorder=2)
    
    # Add improvement annotations
    # Phase 1 to Phase 2
    ax.annotate('', xy=(1, 57), xytext=(0, 20),
               arrowprops=dict(arrowstyle='->', color='#388E3C', lw=3, alpha=0.7))
    ax.text(0.5, 38.5, '+37%',
           ha='center', va='center',
           fontsize=12, fontweight='bold', color='#388E3C',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9', alpha=0.9, edgecolor='#388E3C', linewidth=2))
    
    # Phase 2 to Phase 3
    ax.annotate('', xy=(2, 92), xytext=(1, 57),
               arrowprops=dict(arrowstyle='->', color='#388E3C', lw=3, alpha=0.7))
    ax.text(1.5, 74.5, '+35%',
           ha='center', va='center',
           fontsize=12, fontweight='bold', color='#388E3C',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9', alpha=0.9, edgecolor='#388E3C', linewidth=2))
    
    # Set labels and title
    ax.set_xlabel('Development Phase', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_title('Model Performance Evolution: Accuracy Progression',
                fontsize=16, fontweight='bold', pad=25)
    
    # Set y-axis range
    ax.set_ylim(-10, 100)
    ax.set_xlim(-0.3, 2.3)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
    ax.set_axisbelow(True)
    
    # Add horizontal reference lines
    ax.axhline(y=50, color='#FFA726', linestyle='--', linewidth=1.5, alpha=0.5, label='50% Baseline')
    ax.axhline(y=90, color='#66BB6A', linestyle='--', linewidth=1.5, alpha=0.5, label='90% Target')
    
    # Add legend
    ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
    
    # Add total improvement annotation
    total_improvement = accuracies[-1] - accuracies[0]
    improvement_pct = (accuracies[-1] / accuracies[0] - 1) * 100
    
    improvement_text = f"Total Improvement: {total_improvement}% ({improvement_pct:.0f}% increase)"
    
    ax.text(0.98, 0.02, improvement_text,
           transform=ax.transAxes,
           ha='right', va='bottom',
           fontsize=12, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='#E3F2FD', 
                    edgecolor='#1976D2', linewidth=2, alpha=0.9))
    
    # Improve layout
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/model_performance_evolution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Chart berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_model_performance_evolution()

