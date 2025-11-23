#!/usr/bin/env python3
"""
Script to generate Feature Engineering Pipeline flowchart
Shows the complete pipeline from raw text to features
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import os

def create_feature_engineering_flowchart():
    """Create flowchart showing feature engineering pipeline"""
    
    # Create figure with better proportions
    fig, ax = plt.subplots(figsize=(20, 15))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 14.5)
    ax.axis('off')
    
    # Define colors - more professional palette
    text_processing_color = '#1976D2'  # Blue
    feature_color = '#388E3C'  # Green
    combine_color = '#F57C00'  # Orange
    output_color = '#7B1FA2'  # Purple
    input_color = '#757575'  # Gray
    
    # Define steps with better spacing and positions
    left_x = 2.5
    center_x = 7.5
    right_x = 12
    step_spacing = 1.6
    start_y = 12.5
    
    steps = [
        {
            'name': 'Raw Text\nInput',
            'type': 'input',
            'pos': (left_x, start_y),
            'details': 'Title + Abstract\nfrom papers',
            'color': input_color
        },
        {
            'name': 'Text Cleaning',
            'type': 'process',
            'pos': (left_x, start_y - step_spacing),
            'details': '• Lowercase conversion\n• Remove special chars\n• Remove numbers\n• Normalize whitespace',
            'color': text_processing_color
        },
        {
            'name': 'Tokenization',
            'type': 'process',
            'pos': (left_x, start_y - 2*step_spacing),
            'details': '• Word tokenization\n• Remove stopwords\n• Lemmatization\n• Stemming',
            'color': text_processing_color
        },
        {
            'name': 'TF-IDF\nVectorization',
            'type': 'process',
            'pos': (left_x, start_y - 3*step_spacing),
            'details': '• max_features: 5000\n• ngram_range: (1,2)\n• min_df: 2\n• max_df: 0.95',
            'color': text_processing_color
        },
        {
            'name': 'Feature\nEngineering',
            'type': 'process',
            'pos': (left_x, start_y - 4*step_spacing),
            'details': '• Text length features\n• Word count features\n• Category scores\n• Statistical features',
            'color': feature_color
        },
        {
            'name': 'Feature\nCombination',
            'type': 'combine',
            'pos': (center_x, start_y - 2.5*step_spacing),
            'details': 'Combine:\n• TF-IDF features\n• Engineered features\n• Category features',
            'color': combine_color
        },
        {
            'name': 'Final\nFeature Matrix',
            'type': 'output',
            'pos': (right_x, start_y - 2.5*step_spacing),
            'details': 'Ready for\nML Models',
            'color': output_color
        }
    ]
    
    # Draw main flow (vertical) with better spacing
    main_flow_steps = [s for s in steps if s['type'] in ['input', 'process']]
    box_width = 2.2
    box_height = 1.0
    detail_height = 0.75
    
    for i, step in enumerate(main_flow_steps):
        x, y = step['pos']
        
        # Draw main box
        box = FancyBboxPatch((x - box_width/2, y - box_height/2), 
                            box_width, box_height,
                            boxstyle="round,pad=0.12",
                            facecolor=step['color'],
                            edgecolor='#212121',
                            linewidth=2.5,
                            zorder=3)
        ax.add_patch(box)
        
        # Step name
        text_color = 'white'
        ax.text(x, y, step['name'],
               ha='center', va='center',
               fontsize=12, fontweight='bold', color=text_color,
               zorder=4)
        
        # Details box below (for all steps including input)
        if step['type'] == 'input':
            detail_box = FancyBboxPatch((x - box_width/2 - 0.1, y - box_height/2 - detail_height), 
                                       box_width + 0.2, detail_height,
                                       boxstyle="round,pad=0.08",
                                       facecolor='#FAFAFA',
                                       edgecolor='#BDBDBD',
                                       linewidth=2,
                                       zorder=2)
            ax.add_patch(detail_box)
            
            ax.text(x, y - box_height/2 - detail_height/2, step['details'],
                   ha='center', va='center',
                   fontsize=9, color='#212121',
                   zorder=3)
        elif step['type'] != 'input':
            detail_box = FancyBboxPatch((x - box_width/2 - 0.1, y - box_height/2 - detail_height), 
                                       box_width + 0.2, detail_height,
                                       boxstyle="round,pad=0.08",
                                       facecolor='#FAFAFA',
                                       edgecolor='#BDBDBD',
                                       linewidth=2,
                                       zorder=2)
            ax.add_patch(detail_box)
            
            ax.text(x, y - box_height/2 - detail_height/2, step['details'],
                   ha='center', va='center',
                   fontsize=9, color='#212121',
                   zorder=3)
        
        # Draw vertical arrow
        if i < len(main_flow_steps) - 1:
            curr_y = y - box_height/2 - detail_height
            next_y = main_flow_steps[i+1]['pos'][1] + box_height/2
            
            arrow = FancyArrowPatch((x, curr_y), (x, next_y),
                                   arrowstyle='->',
                                   mutation_scale=30,
                                   color='#424242',
                                   linewidth=3.5,
                                   zorder=1)
            ax.add_patch(arrow)
    
    # Draw horizontal flow to combination with better alignment
    tfidf_step = main_flow_steps[3]  # TF-IDF step
    feature_step = main_flow_steps[4]  # Feature Engineering step
    combine_step = steps[5]  # Feature Combination
    
    # Calculate arrow start/end points
    tfidf_x = tfidf_step['pos'][0]
    tfidf_y = tfidf_step['pos'][1] - box_height/2 - detail_height
    feat_x = feature_step['pos'][0]
    feat_y = feature_step['pos'][1] - box_height/2 - detail_height
    
    combine_x, combine_y = combine_step['pos']
    combine_w, combine_h = 2.4, 1.6
    
    # Arrow from TF-IDF to Combination
    arrow1 = FancyArrowPatch((tfidf_x + box_width/2, tfidf_y), 
                            (combine_x - combine_w/2, combine_y - 0.3),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow1)
    
    # Arrow from Feature Engineering to Combination
    arrow2 = FancyArrowPatch((feat_x + box_width/2, feat_y), 
                            (combine_x - combine_w/2, combine_y + 0.3),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow2)
    
    # Draw combination box
    combine_box = FancyBboxPatch((combine_x - combine_w/2, combine_y - combine_h/2), 
                                 combine_w, combine_h,
                                 boxstyle="round,pad=0.12",
                                 facecolor=combine_step['color'],
                                 edgecolor='#212121',
                                 linewidth=2.5,
                                 zorder=3)
    ax.add_patch(combine_box)
    
    ax.text(combine_x, combine_y + 0.25, combine_step['name'],
           ha='center', va='center',
           fontsize=12, fontweight='bold', color='white',
           zorder=4)
    
    ax.text(combine_x, combine_y - 0.25, combine_step['details'],
           ha='center', va='center',
           fontsize=10, color='white',
           zorder=4)
    
    # Draw final output box
    output_step = steps[6]
    output_x, output_y = output_step['pos']
    output_w, output_h = box_width, box_height
    
    output_box = FancyBboxPatch((output_x - output_w/2, output_y - output_h/2),
                               output_w, output_h,
                               boxstyle="round,pad=0.12",
                               facecolor=output_step['color'],
                               edgecolor='#212121',
                               linewidth=2.5,
                               zorder=3)
    ax.add_patch(output_box)
    
    ax.text(output_x, output_y, output_step['name'],
           ha='center', va='center',
           fontsize=12, fontweight='bold', color='white',
           zorder=4)
    
    # Add small detail text for output
    detail_output = FancyBboxPatch((output_x - output_w/2 - 0.1, output_y - output_h/2 - 0.5),
                                  output_w + 0.2, 0.4,
                                  boxstyle="round,pad=0.05",
                                  facecolor='#FAFAFA',
                                  edgecolor='#BDBDBD',
                                  linewidth=1.5,
                                  zorder=2)
    ax.add_patch(detail_output)
    
    ax.text(output_x, output_y - output_h/2 - 0.25, output_step['details'],
           ha='center', va='center',
           fontsize=9, color='#212121',
           zorder=3)
    
    # Arrow from combination to output
    arrow3 = FancyArrowPatch((combine_x + combine_w/2, combine_y), 
                            (output_x - output_w/2, output_y),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow3)
    
    # Add labels for feature types with better positioning
    label_y1 = combine_y - combine_h/2 - 0.8
    label_y2 = combine_y - combine_h/2 - 1.6
    
    ax.text(combine_x - 0.8, label_y1, 'TF-IDF\n(5000 dims)',
           ha='center', va='top',
           fontsize=10, fontweight='bold', color='#1976D2',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#E3F2FD', alpha=0.9, edgecolor='#1976D2', linewidth=2))
    
    ax.text(combine_x + 0.8, label_y1, 'Engineered\n(14 dims)',
           ha='center', va='top',
           fontsize=10, fontweight='bold', color='#388E3C',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9', alpha=0.9, edgecolor='#388E3C', linewidth=2))
    
    # Add title
    fig.suptitle('Feature Engineering Pipeline for Paper Classification',
                fontsize=22, fontweight='bold', y=0.98,
                color='#212121')
    
    # Add subtitle
    ax.text(center_x, 13.8, 'Complete pipeline from raw text to machine learning features',
           ha='center', va='center',
           fontsize=13, style='italic', color='#616161')
    
    # Add note with better styling
    note_text = "The pipeline combines text-based features (TF-IDF) with engineered features\n" \
               "(text statistics, category scores) to create a comprehensive feature representation."
    note_box = FancyBboxPatch((center_x - 4.5, 0.4), 9, 0.7,
                             boxstyle="round,pad=0.15",
                             facecolor='#FFFDE7',
                             edgecolor='#FBC02D',
                             linewidth=2.5,
                             zorder=1)
    ax.add_patch(note_box)
    
    ax.text(center_x, 0.75, 'Note:',
           ha='center', va='top',
           fontsize=12, fontweight='bold', color='#F57F17')
    ax.text(center_x, 0.5, note_text,
           ha='center', va='top',
           fontsize=11, style='italic', color='#424242')
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/feature_engineering_pipeline.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✅ Flowchart berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_feature_engineering_flowchart()

