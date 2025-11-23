#!/usr/bin/env python3
"""
Script to generate External Test Case Design Matrix visualization
Shows test case documentation from simple_final_test.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import os

def create_external_test_case_matrix():
    """Create design matrix visualization of external test cases"""
    
    # Test cases data from simple_final_test.py
    test_cases = [
        {'#': 1, 'Test Case': 'AI Research', 'Category': 'Computer Science', 'Type': 'Standard', 'Key Terms': 'deep learning, neural networks, AI, ML'},
        {'#': 2, 'Test Case': 'Database Systems', 'Category': 'Computer Science', 'Type': 'Standard', 'Key Terms': 'database, SQL, big data, query'},
        {'#': 3, 'Test Case': 'Quantum Physics', 'Category': 'Physics', 'Type': 'Standard', 'Key Terms': 'quantum mechanics, particles, entanglement'},
        {'#': 4, 'Test Case': 'Relativity', 'Category': 'Physics', 'Type': 'Standard', 'Key Terms': 'general relativity, spacetime, cosmology'},
        {'#': 5, 'Test Case': 'Abstract Algebra', 'Category': 'Mathematics', 'Type': 'Standard', 'Key Terms': 'group theory, linear algebra, matrices'},
        {'#': 6, 'Test Case': 'Analysis', 'Category': 'Mathematics', 'Type': 'Standard', 'Key Terms': 'real analysis, calculus, topology'},
        {'#': 7, 'Test Case': 'Molecular Biology', 'Category': 'Biology', 'Type': 'Standard', 'Key Terms': 'genetics, DNA, protein synthesis'},
        {'#': 8, 'Test Case': 'Ecology', 'Category': 'Biology', 'Type': 'Standard', 'Key Terms': 'ecosystem, biodiversity, evolution'},
        {'#': 9, 'Test Case': 'Mechanical Engineering', 'Category': 'Engineering', 'Type': 'Standard', 'Key Terms': 'robotics, control systems, materials'},
        {'#': 10, 'Test Case': 'Electrical Engineering', 'Category': 'Engineering', 'Type': 'Standard', 'Key Terms': 'circuits, electronics, signal processing'},
        {'#': 11, 'Test Case': 'Computational Biology', 'Category': 'Computer Science', 'Type': 'Challenging', 'Key Terms': 'bioinformatics, ML algorithms'},
        {'#': 12, 'Test Case': 'Mathematical Physics', 'Category': 'Physics', 'Type': 'Challenging', 'Key Terms': 'differential equations, group theory'},
        {'#': 13, 'Test Case': 'Biomedical Engineering', 'Category': 'Engineering', 'Type': 'Challenging', 'Key Terms': 'medical devices, biomaterials'},
    ]
    
    # Category colors
    category_colors = {
        'Computer Science': '#2E86AB',
        'Physics': '#A23B72',
        'Mathematics': '#F18F01',
        'Biology': '#06A77D',
        'Engineering': '#D4A5A5'
    }
    
    # Create figure
    fig, ax = plt.subplots(figsize=(20, 14))
    ax.axis('off')
    
    # Title
    fig.suptitle('External Test Case Design Matrix', fontsize=20, fontweight='bold', y=0.98)
    
    # Table dimensions
    header_y = 0.90
    row_height = 0.055
    start_y = header_y - 0.06
    
    # Column positions and widths
    col_info = [
        ('#', 0.05, 0.04),
        ('Test Case', 0.10, 0.20),
        ('Category', 0.31, 0.18),
        ('Type', 0.50, 0.15),
        ('Key Terms', 0.66, 0.30)
    ]
    
    # Draw header
    header_box = Rectangle((0.05, header_y - 0.05), 0.9, 0.05,
                          linewidth=2.5, edgecolor='#212121', facecolor='#424242', alpha=0.9)
    ax.add_patch(header_box)
    
    for col_name, x_start, width in col_info:
        ax.text(x_start + width/2, header_y - 0.025, col_name,
               ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    
    # Draw table rows
    for idx, test in enumerate(test_cases):
        y_pos = start_y - idx * row_height
        
        # Get category color
        cat_color = category_colors.get(test['Category'], '#E0E0E0')
        
        # Alternate row colors
        if idx % 2 == 0:
            row_box = Rectangle((0.05, y_pos - row_height), 0.9, row_height,
                               linewidth=1, edgecolor='#BDBDBD', facecolor='#FAFAFA', alpha=0.5)
        else:
            row_box = Rectangle((0.05, y_pos - row_height), 0.9, row_height,
                               linewidth=1, edgecolor='#BDBDBD', facecolor='white', alpha=0.8)
        ax.add_patch(row_box)
        
        # Category color box
        cat_box = Rectangle((0.31, y_pos - row_height), 0.18, row_height,
                           linewidth=1, edgecolor='#212121', facecolor=cat_color, alpha=0.3)
        ax.add_patch(cat_box)
        
        # Type color (challenging = orange, standard = gray)
        type_color = '#FFA726' if test['Type'] == 'Challenging' else '#E0E0E0'
        type_box = Rectangle((0.50, y_pos - row_height), 0.15, row_height,
                            linewidth=1, edgecolor='#212121', facecolor=type_color, alpha=0.4)
        ax.add_patch(type_box)
        
        # Draw cell content
        values = [
            str(test['#']),
            test['Test Case'],
            test['Category'],
            test['Type'],
            test['Key Terms']
        ]
        
        for i, ((col_name, x_start, width), value) in enumerate(zip(col_info, values)):
            if i == 2:  # Category column
                text_color = '#212121'
                font_weight = 'bold'
            elif i == 3:  # Type column
                text_color = '#424242'
                font_weight = 'bold'
            else:
                text_color = '#212121'
                font_weight = 'normal'
            
            ax.text(x_start + width/2, y_pos - row_height/2, value,
                   ha='center', va='center', fontsize=10, 
                   color=text_color, fontweight=font_weight)
    
    # Summary section
    summary_y = start_y - (len(test_cases) + 1) * row_height - 0.05
    
    summary_box = Rectangle((0.05, summary_y - 0.12), 0.9, 0.12,
                           linewidth=2, edgecolor='#1976D2', facecolor='#E3F2FD', alpha=0.8)
    ax.add_patch(summary_box)
    
    ax.text(0.5, summary_y - 0.02, 'Test Case Distribution Summary',
           ha='center', va='top', fontsize=14, fontweight='bold', color='#1976D2')
    
    # Count by category
    category_counts = {}
    for test in test_cases:
        cat = test['Category']
        category_counts[cat] = category_counts.get(cat, 0) + 1
    
    summary_text = f"Total Test Cases: {len(test_cases)}  |  "
    summary_text += "  |  ".join([f"{cat}: {count}" for cat, count in sorted(category_counts.items())])
    summary_text += f"\nStandard Cases: {sum(1 for t in test_cases if t['Type'] == 'Standard')}  |  "
    summary_text += f"Challenging Cases: {sum(1 for t in test_cases if t['Type'] == 'Challenging')}"
    
    ax.text(0.5, summary_y - 0.06, summary_text,
           ha='center', va='top', fontsize=11, fontweight='bold', color='#424242')
    
    # Legend
    legend_y = summary_y - 0.15
    
    legend_elements = [
        mpatches.Patch(facecolor='#2E86AB', alpha=0.3, label='Computer Science'),
        mpatches.Patch(facecolor='#A23B72', alpha=0.3, label='Physics'),
        mpatches.Patch(facecolor='#F18F01', alpha=0.3, label='Mathematics'),
        mpatches.Patch(facecolor='#06A77D', alpha=0.3, label='Biology'),
        mpatches.Patch(facecolor='#D4A5A5', alpha=0.3, label='Engineering'),
        mpatches.Patch(facecolor='#FFA726', alpha=0.4, label='Challenging'),
        mpatches.Patch(facecolor='#E0E0E0', alpha=0.4, label='Standard')
    ]
    
    ax.legend(handles=legend_elements, loc='lower left', 
             bbox_to_anchor=(0.05, legend_y), ncol=7, fontsize=10, framealpha=0.9)
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/external_test_case_matrix.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Design matrix berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_external_test_case_matrix()

