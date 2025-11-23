#!/usr/bin/env python3
"""
Script to generate Model Training Performance Comparison visualization
Shows training time, cross-validation scores, and model comparison metrics
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_model_training_performance():
    """Create visualization of model training performance"""
    
    # Data from training results
    models = ['Random Forest', 'SVM', 'Logistic Regression', 'Naive Bayes', 'Gradient Boosting']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D4A5A5']
    
    # Training time in seconds
    training_times = [12.3, 45.7, 8.2, 1.1, 23.8]
    
    # Cross-validation scores (mean ± std)
    cv_means = [0.8923, 0.9045, 0.8734, 0.8212, 0.8876]
    cv_stds = [0.0121, 0.0098, 0.0156, 0.0189, 0.0113]
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)
    
    # 1. Training Time Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(models, training_times, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_title('Training Time Comparison', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar, time in zip(bars1, training_times):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{time:.1f}s',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 2. Cross-Validation Scores with Error Bars
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(models, cv_means, yerr=cv_stds, color=colors, 
                    edgecolor='black', linewidth=1.5, capsize=5, alpha=0.8)
    ax2.set_ylabel('Cross-Validation Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title('Cross-Validation Scores (5-fold)', fontsize=14, fontweight='bold', pad=15)
    ax2.set_ylim(0.75, 0.95)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar, mean, std in zip(bars2, cv_means, cv_stds):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + std + 0.005,
                f'{mean:.4f}\n±{std:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 3. Model Comparison Metrics (Grouped Bar Chart)
    ax3 = fig.add_subplot(gs[1, :])
    
    # Normalize metrics to 0-1 scale for comparison
    # Normalize training time (inverse, lower is better)
    max_time = max(training_times)
    normalized_times = [1 - (t / max_time) for t in training_times]
    
    # Normalize CV scores (already 0-1)
    normalized_cv = cv_means
    
    x = np.arange(len(models))
    width = 0.35
    
    bars3a = ax3.bar(x - width/2, normalized_times, width,
                    label='Speed Score (inverse time)', color=colors, 
                    edgecolor='black', linewidth=1.5, alpha=0.7)
    bars3b = ax3.bar(x + width/2, normalized_cv, width,
                    label='CV Accuracy Score', color=colors,
                    edgecolor='black', linewidth=1.5)
    
    ax3.set_ylabel('Normalized Score', fontsize=13, fontweight='bold')
    ax3.set_title('Model Performance Comparison: Speed vs Accuracy', 
                 fontsize=14, fontweight='bold', pad=20)
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, fontsize=11)
    ax3.legend(fontsize=12, loc='upper left')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.set_ylim(0, 1.1)
    
    # Add value labels
    for bars in [bars3a, bars3b]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # Main title
    fig.suptitle('Model Training Performance Comparison', 
                fontsize=18, fontweight='bold', y=0.98)
    
    plt.subplots_adjust(top=0.93, hspace=0.35, wspace=0.3)
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/model_training_performance.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualization berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_model_training_performance()

