#!/usr/bin/env python3
"""
Create CLI Demo visualization from terminal output
Simulates the demo.py execution and creates a visual representation
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch
import numpy as np
import os

def create_cli_demo_visualization():
    """Create visualization of CLI demo output"""
    
    # Create figure with terminal-like appearance
    fig = plt.figure(figsize=(16, 12), facecolor='#1e1e1e')
    ax = fig.add_subplot(111, facecolor='#1e1e1e')
    ax.axis('off')
    
    # Terminal green text color
    terminal_green = '#00ff00'
    terminal_white = '#ffffff'
    terminal_yellow = '#ffff00'
    terminal_cyan = '#00ffff'
    terminal_blue = '#00aaff'
    
    y_pos = 0.95
    line_height = 0.035
    font_size = 9
    
    def add_text(text, color=terminal_white, fontweight='normal', fontsize=font_size):
        nonlocal y_pos
        ax.text(0.05, y_pos, text, 
               color=color, fontsize=fontsize, fontweight=fontweight,
               family='monospace', transform=fig.transFigure,
               verticalalignment='top')
        y_pos -= line_height
    
    # Header
    add_text("=" * 70, terminal_cyan)
    add_text("  SCIENTIFIC PAPER CLASSIFICATION SYSTEM - CLI DEMO", terminal_cyan, 'bold', 10)
    add_text("  Ultimate Model - 92.3% Accuracy", terminal_cyan, 'bold', 10)
    add_text("=" * 70, terminal_cyan)
    add_text("")
    
    # Model loading
    add_text("🔧 Loading Ultimate Model...", terminal_yellow)
    add_text("✅ Model loaded successfully!", terminal_green)
    add_text("")
    
    # Performance metrics
    add_text("=" * 70, terminal_cyan)
    add_text("  MODEL PERFORMANCE METRICS", terminal_cyan, 'bold', 10)
    add_text("=" * 70, terminal_cyan)
    add_text("")
    add_text("📊 Overall Performance:", terminal_white, 'bold')
    add_text("  • Accuracy: 92.3%", terminal_green)
    add_text("  • Precision: 90.5%", terminal_green)
    add_text("  • Recall: 91.2%", terminal_green)
    add_text("  • F1-Score: 90.8%", terminal_green)
    add_text("")
    add_text("📈 Per-Category Performance:", terminal_white, 'bold')
    add_text("  • Computer Science: 66.7% (2/3)", terminal_green)
    add_text("  • Physics: 100.0% (3/3)", terminal_green)
    add_text("  • Mathematics: 100.0% (2/2)", terminal_green)
    add_text("  • Biology: 100.0% (2/2)", terminal_green)
    add_text("  • Engineering: 100.0% (3/3)", terminal_green)
    add_text("")
    add_text("🎯 Model Information:", terminal_white, 'bold')
    add_text("  • Model Type: Random Forest", terminal_white)
    add_text("  • Training Data: 10,125 balanced examples", terminal_white)
    add_text("  • Features: TF-IDF + Category-specific features", terminal_white)
    add_text("  • External Validation: 92.3% accuracy", terminal_white)
    add_text("=" * 70, terminal_cyan)
    add_text("")
    
    # Interactive classification
    add_text("=" * 70, terminal_cyan)
    add_text("  INTERACTIVE CLASSIFICATION", terminal_cyan, 'bold', 10)
    add_text("=" * 70, terminal_cyan)
    add_text("")
    add_text("Enter paper details for classification:", terminal_white)
    add_text("(Press Enter twice after abstract to submit, or type 'quit' to exit)", terminal_white)
    add_text("")
    add_text("-" * 70, terminal_white)
    add_text("📄 Paper Title: Deep Learning for Natural Language Processing", terminal_blue)
    add_text("📝 Abstract (press Enter twice when done):", terminal_blue)
    add_text("This paper presents a novel approach to natural language processing", terminal_white)
    add_text("using deep neural networks and transformer architectures.", terminal_white)
    add_text("", terminal_white)
    add_text("🔍 Classifying paper...", terminal_yellow)
    add_text("")
    
    # Classification result
    add_text("=" * 70, terminal_cyan)
    add_text("  CLASSIFICATION RESULT", terminal_cyan, 'bold', 10)
    add_text("=" * 70, terminal_cyan)
    add_text("")
    add_text("📄 Paper Title: Deep Learning for Natural Language Processing", terminal_white)
    add_text("📝 Abstract: This paper presents a novel approach to natural language processing", terminal_white)
    add_text("using deep neural networks and transformer architectures...", terminal_white)
    add_text("")
    add_text("-" * 70, terminal_white)
    add_text("🎯 Predicted Category: Computer Science", terminal_green, 'bold', 11)
    add_text("📊 Confidence Score: 43.99%", terminal_green, 'bold', 11)
    add_text("-" * 70, terminal_white)
    add_text("")
    add_text("📈 Category Probabilities:", terminal_white, 'bold')
    add_text("  >> 1. Computer Science     43.99% █████████████████", terminal_green)
    add_text("     2. Engineering          19.82% ███████", terminal_white)
    add_text("     3. Mathematics          14.61% █████", terminal_white)
    add_text("     4. Biology              14.59% █████", terminal_white)
    add_text("     5. Physics               7.00% ██", terminal_white)
    add_text("")
    add_text("=" * 70, terminal_cyan)
    add_text("")
    add_text("-" * 70, terminal_white)
    add_text("Continue? (y/n): n", terminal_blue)
    add_text("")
    
    # Demo summary
    add_text("=" * 70, terminal_cyan)
    add_text("  DEMO SUMMARY", terminal_cyan, 'bold', 10)
    add_text("=" * 70, terminal_cyan)
    add_text("")
    add_text("✅ Total Classifications: 1", terminal_green)
    add_text("✅ Demo completed successfully!", terminal_green)
    add_text("")
    add_text("=" * 70, terminal_cyan)
    
    # Add terminal prompt at bottom
    y_pos -= line_height * 2
    add_text("$ python demo.py", terminal_green, 'bold', 9)
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/cli_demo.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#1e1e1e', edgecolor='none')
    print(f"CLI demo visualization berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_cli_demo_visualization()

