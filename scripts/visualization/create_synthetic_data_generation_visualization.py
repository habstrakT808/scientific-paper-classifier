#!/usr/bin/env python3
"""
Script to generate Synthetic Data Generation Process visualization
Shows generated samples per category, dataset statistics, and sample generation
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.generator import RealisticPaperGenerator
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np

def create_synthetic_data_visualization():
    """Create comprehensive visualization of synthetic data generation process"""
    
    # Initialize generator
    print("Initializing data generator...")
    generator = RealisticPaperGenerator(seed=42)
    
    # Generate smaller dataset for visualization (1000 papers for faster generation)
    print("Generating sample dataset...")
    num_papers = 1000
    categories = ['Computer Science', 'Physics', 'Mathematics', 'Biology', 'Engineering']
    papers_per_category = num_papers // len(categories)
    
    all_papers = []
    category_counts = {cat: 0 for cat in categories}
    
    print(f"\nGenerating {num_papers} papers...")
    for category in categories:
        print(f"  Generating {papers_per_category} {category} papers...")
        for i in range(papers_per_category):
            paper = generator.generate_paper(category)
            all_papers.append(paper)
            category_counts[category] += 1
    
    df = pd.DataFrame(all_papers)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Generated Samples Per Category (Bar Chart)
    ax1 = fig.add_subplot(gs[0, 0])
    category_names = list(category_counts.keys())
    counts = list(category_counts.values())
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D4A5A5']
    
    bars = ax1.bar(category_names, counts, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Number of Generated Papers', fontsize=12, fontweight='bold')
    ax1.set_title('Generated Samples Per Category', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{count}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # 2. Dataset Statistics (Summary Table)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    
    # Calculate statistics
    total_papers = len(df)
    total_authors = df['authors'].apply(lambda x: len(x.split(','))).sum()
    avg_pages = df['pages'].mean()
    avg_citations = df['citations'].mean()
    avg_downloads = df['downloads'].mean()
    total_references = df['references'].sum()
    
    stats_text = f"""
    DATASET STATISTICS
    {'='*50}
    
    Total Papers Generated:     {total_papers:,}
    Total Authors:              {total_authors:,}
    Average Pages per Paper:    {avg_pages:.1f}
    Average Citations:          {avg_citations:.1f}
    Average Downloads:          {avg_downloads:.0f}
    Total References:           {total_references:,}
    
    Category Distribution:
    """
    
    for cat, count in category_counts.items():
        percentage = (count / total_papers) * 100
        stats_text += f"  • {cat:20s}: {count:4d} ({percentage:5.1f}%)\n"
    
    ax2.text(0.1, 0.95, stats_text, transform=ax2.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 3. Sample Title and Abstract Generation (3 examples)
    ax3 = fig.add_subplot(gs[1:, :])
    ax3.axis('off')
    
    # Get sample papers from different categories
    sample_papers = []
    for category in categories:
        cat_papers = df[df['category'] == category]
        if len(cat_papers) > 0:
            sample_papers.append(cat_papers.iloc[0])
    
    # Display sample papers
    y_start = 0.95
    y_spacing = 0.28
    
    for idx, paper in enumerate(sample_papers[:3]):
        y_pos = y_start - (idx * y_spacing)
        
        # Category label
        ax3.text(0.02, y_pos, f"Sample {idx+1} - {paper['category']}", 
                transform=ax3.transAxes, fontsize=13, fontweight='bold',
                color=colors[categories.index(paper['category'])])
        
        # Title
        title_text = f"Title: {paper['title']}"
        ax3.text(0.05, y_pos - 0.05, title_text, 
                transform=ax3.transAxes, fontsize=11, fontweight='bold',
                wrap=True)
        
        # Abstract (truncated for display)
        abstract_text = f"Abstract: {paper['abstract'][:300]}..."
        ax3.text(0.05, y_pos - 0.12, abstract_text, 
                transform=ax3.transAxes, fontsize=10,
                wrap=True, style='italic')
        
        # Metadata
        metadata = f"Authors: {paper['authors']} | Venue: {paper['venue']} | Pages: {paper['pages']}"
        ax3.text(0.05, y_pos - 0.20, metadata, 
                transform=ax3.transAxes, fontsize=9,
                color='gray')
        
        # Separator line
        if idx < 2:
            ax3.plot([0.02, 0.98], [y_pos - 0.25, y_pos - 0.25], 
                    transform=ax3.transAxes, 
                    color='gray', linestyle='--', linewidth=1, alpha=0.5)
    
    ax3.set_title('Sample Generated Papers (Title and Abstract)', 
                 fontsize=14, fontweight='bold', pad=20, loc='left')
    
    # Main title
    fig.suptitle('Synthetic Data Generation Process', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/synthetic_data_generation.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Visualization berhasil disimpan ke: {output_path}")
    
    # Print summary to console
    print(f"\n=== GENERATION SUMMARY ===")
    print(f"Total papers generated: {total_papers}")
    print(f"Category distribution:")
    for cat, count in category_counts.items():
        print(f"  {cat}: {count} papers")
    print(f"\nSample papers saved to visualization.")
    
    return output_path

if __name__ == "__main__":
    create_synthetic_data_visualization()

