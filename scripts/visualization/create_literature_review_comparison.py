#!/usr/bin/env python3
"""
Script to generate Literature Review Performance Comparison bar chart
Compares accuracy from Wang et al., Kumar et al., and Our System
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def create_literature_review_comparison():
    """Create bar chart comparing paper classification performance"""
    
    # Data untuk comparison
    studies = ['Wang et al.', 'Kumar et al.', 'Our System']
    accuracies = [92.3, 85.7, 92.3]
    
    # Warna untuk setiap bar
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    # Create figure dengan ukuran yang sesuai
    plt.figure(figsize=(10, 6))
    
    # Create bar chart
    bars = plt.bar(studies, accuracies, color=colors, width=0.6, edgecolor='black', linewidth=1.5)
    
    # Add value labels di atas setiap bar
    for i, (study, acc) in enumerate(zip(studies, accuracies)):
        plt.text(i, acc + 1, f'{acc}%', ha='center', va='bottom', 
                fontsize=12, fontweight='bold')
    
    # Set labels dan title
    plt.xlabel('Research Studies', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Paper Classification Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    
    # Set y-axis range untuk visualisasi yang lebih baik
    plt.ylim(0, 100)
    
    # Add grid untuk readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Improve layout
    plt.tight_layout()
    
    # Ensure images directory exists
    os.makedirs('images', exist_ok=True)
    
    # Save figure
    output_path = 'images/literature_review_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Chart berhasil disimpan ke: {output_path}")
    
    # Show plot
    plt.show()
    
    return output_path

if __name__ == "__main__":
    create_literature_review_comparison()

