#!/usr/bin/env python3
"""
Script to generate Training Pipeline Architecture flowchart
Shows the complete training process from data to model
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

def create_training_pipeline_architecture():
    """Create flowchart showing training pipeline architecture"""
    
    # Create figure with better proportions
    fig, ax = plt.subplots(figsize=(22, 18))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 17)
    ax.axis('off')
    
    # Define colors
    data_color = '#9E9E9E'  # Gray
    process_color = '#1976D2'  # Blue
    feature_color = '#388E3C'  # Green
    model_color = '#F57C00'  # Orange
    output_color = '#7B1FA2'  # Purple
    
    # Define steps with better spacing
    left_x = 2.5
    center_x = 8
    right_x = 13.5
    step_spacing = 1.8  # Increased spacing
    start_y = 15
    
    # Main flow steps
    steps = [
        {
            'name': 'Data\nPreparation',
            'type': 'data',
            'pos': (left_x, start_y),
            'details': 'Load data + Strong examples\n10,125 balanced examples',
            'color': data_color
        },
        {
            'name': 'Text\nCleaning',
            'type': 'process',
            'pos': (left_x, start_y - step_spacing),
            'details': 'Lowercase + Remove special chars\nNormalize whitespace',
            'color': process_color
        },
        {
            'name': 'Category\nFeatures',
            'type': 'feature',
            'pos': (left_x, start_y - 2*step_spacing),
            'details': 'Category scores & ratios\nText metrics',
            'color': feature_color
        },
        {
            'name': 'TF-IDF\nVectorization',
            'type': 'feature',
            'pos': (left_x, start_y - 3*step_spacing),
            'details': '3000 features, ngram(1,2)\nsublinear_tf=True',
            'color': feature_color
        },
        {
            'name': 'Feature\nNormalization',
            'type': 'process',
            'pos': (left_x, start_y - 4*step_spacing),
            'details': 'StandardScaler\nZero mean, unit variance',
            'color': process_color
        },
        {
            'name': 'Feature\nCombination',
            'type': 'combine',
            'pos': (center_x, start_y - 2*step_spacing),
            'details': 'Combine TF-IDF +\nEngineered features',
            'color': feature_color
        },
        {
            'name': 'Label\nEncoding',
            'type': 'process',
            'pos': (center_x, start_y - 3*step_spacing),
            'details': 'LabelEncoder\n5 categories',
            'color': process_color
        },
        {
            'name': 'Train/Test\nSplit',
            'type': 'process',
            'pos': (center_x, start_y - 4*step_spacing),
            'details': '80/20 split, Stratified\nrandom_state=42',
            'color': process_color
        },
        {
            'name': 'Random Forest\nTraining',
            'type': 'model',
            'pos': (right_x, start_y - 2*step_spacing),
            'details': '300 estimators, depth=20\nclass_weight=balanced',
            'color': model_color
        },
        {
            'name': 'Model\nEvaluation',
            'type': 'output',
            'pos': (right_x, start_y - 3*step_spacing),
            'details': 'Accuracy: 92.3%\nClassification report',
            'color': output_color
        },
        {
            'name': 'Model\nSaving',
            'type': 'output',
            'pos': (right_x, start_y - 4*step_spacing),
            'details': 'Save: model, encoder\ntfidf, scaler',
            'color': output_color
        }
    ]
    
    # Draw boxes with better sizing
    box_width = 2.2
    box_height = 0.9
    detail_height = 0.6  # Reduced detail height
    
    for step in steps:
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
        ax.text(x, y, step['name'],
               ha='center', va='center',
               fontsize=11, fontweight='bold', color='white',
               zorder=4)
        
        # Details box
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
               fontsize=8.5, color='#212121',
               zorder=3)
    
    # Draw arrows - main vertical flow (left)
    left_steps = [s for s in steps if s['pos'][0] == left_x]
    for i in range(len(left_steps) - 1):
        x = left_steps[i]['pos'][0]
        curr_y = left_steps[i]['pos'][1] - box_height/2 - detail_height
        next_y = left_steps[i+1]['pos'][1] + box_height/2
        
        arrow = FancyArrowPatch((x, curr_y), (x, next_y),
                               arrowstyle='->',
                               mutation_scale=30,
                               color='#424242',
                               linewidth=3.5,
                               zorder=1)
        ax.add_patch(arrow)
    
    # Draw arrows - horizontal to combination
    tfidf_step = [s for s in steps if 'TF-IDF' in s['name']][0]
    feature_step = [s for s in steps if 'Category' in s['name']][0]
    norm_step = [s for s in steps if 'Normalization' in s['name']][0]
    combine_step = [s for s in steps if 'Feature\nCombination' in s['name']][0]
    
    # Arrow from Category Features to Combination
    feat_x = feature_step['pos'][0]
    feat_y = feature_step['pos'][1] - box_height/2 - detail_height
    combine_x = combine_step['pos'][0] - box_width/2
    combine_y = combine_step['pos'][1] + 0.15
    
    arrow1 = FancyArrowPatch((feat_x + box_width/2, feat_y), (combine_x, combine_y),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow1)
    
    # Arrow from TF-IDF to Combination
    tfidf_x = tfidf_step['pos'][0]
    tfidf_y = tfidf_step['pos'][1] - box_height/2 - detail_height
    combine_y2 = combine_step['pos'][1] - 0.15
    
    arrow2 = FancyArrowPatch((tfidf_x + box_width/2, tfidf_y), (combine_x, combine_y2),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow2)
    
    # Arrow from Normalization to Combination (via TF-IDF path)
    norm_x = norm_step['pos'][0]
    norm_y = norm_step['pos'][1] - box_height/2 - detail_height
    # Connect to TF-IDF first, then to combination
    mid_x = tfidf_x + box_width/2
    mid_y = tfidf_y
    
    arrow3 = FancyArrowPatch((norm_x + box_width/2, norm_y), (mid_x, mid_y),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow3)
    
    # Draw arrows - center flow
    center_steps = [s for s in steps if s['pos'][0] == center_x]
    for i in range(len(center_steps) - 1):
        x = center_steps[i]['pos'][0]
        curr_y = center_steps[i]['pos'][1] - box_height/2 - detail_height
        next_y = center_steps[i+1]['pos'][1] + box_height/2
        
        arrow = FancyArrowPatch((x, curr_y), (x, next_y),
                               arrowstyle='->',
                               mutation_scale=30,
                               color='#424242',
                               linewidth=3.5,
                               zorder=1)
        ax.add_patch(arrow)
    
    # Arrow from Combination to Label Encoding
    combine_bottom = combine_step['pos'][1] - box_height/2 - detail_height
    label_top = center_steps[1]['pos'][1] + box_height/2
    
    arrow4 = FancyArrowPatch((combine_step['pos'][0], combine_bottom),
                            (center_steps[1]['pos'][0], label_top),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow4)
    
    # Draw arrows - horizontal to training
    split_step = [s for s in steps if 'Train/Test' in s['name']][0]
    train_step = [s for s in steps if 'Random Forest' in s['name']][0]
    
    split_x = split_step['pos'][0] + box_width/2
    split_y = split_step['pos'][1]
    train_x = train_step['pos'][0] - box_width/2
    train_y = train_step['pos'][1]
    
    arrow5 = FancyArrowPatch((split_x, split_y), (train_x, train_y),
                            arrowstyle='->',
                            mutation_scale=30,
                            color='#424242',
                            linewidth=3.5,
                            zorder=1)
    ax.add_patch(arrow5)
    
    # Draw arrows - right flow
    right_steps = [s for s in steps if s['pos'][0] == right_x]
    for i in range(len(right_steps) - 1):
        x = right_steps[i]['pos'][0]
        curr_y = right_steps[i]['pos'][1] - box_height/2 - detail_height
        next_y = right_steps[i+1]['pos'][1] + box_height/2
        
        arrow = FancyArrowPatch((x, curr_y), (x, next_y),
                               arrowstyle='->',
                               mutation_scale=30,
                               color='#424242',
                               linewidth=3.5,
                               zorder=1)
        ax.add_patch(arrow)
    
    # Add title
    fig.suptitle('Training Pipeline Architecture: Ultimate Model Training Process',
                fontsize=20, fontweight='bold', y=0.98,
                color='#212121')
    
    # Add subtitle
    ax.text(center_x, 16.3, 'Complete pipeline from data preparation to model deployment',
           ha='center', va='center',
           fontsize=13, style='italic', color='#616161')
    
    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor=data_color, edgecolor='#212121', label='Data Processing'),
        mpatches.Patch(facecolor=process_color, edgecolor='#212121', label='Text Processing'),
        mpatches.Patch(facecolor=feature_color, edgecolor='#212121', label='Feature Engineering'),
        mpatches.Patch(facecolor=model_color, edgecolor='#212121', label='Model Training'),
        mpatches.Patch(facecolor=output_color, edgecolor='#212121', label='Output/Evaluation')
    ]
    
    ax.legend(handles=legend_elements, loc='lower left', fontsize=11, 
             framealpha=0.9, bbox_to_anchor=(0.02, 0.02))
    
    # Add note
    note_text = "The pipeline ensures balanced data, comprehensive feature engineering,\n" \
               "and bias elimination through class weighting for optimal performance."
    note_box = FancyBboxPatch((center_x - 4.5, 0.5), 9, 0.7,
                             boxstyle="round,pad=0.15",
                             facecolor='#FFFDE7',
                             edgecolor='#FBC02D',
                             linewidth=2.5,
                             zorder=1)
    ax.add_patch(note_box)
    
    ax.text(center_x, 0.85, 'Note:',
           ha='center', va='top',
           fontsize=12, fontweight='bold', color='#F57F17')
    ax.text(center_x, 0.6, note_text,
           ha='center', va='top',
           fontsize=11, style='italic', color='#424242')
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    output_path = 'images/training_pipeline_architecture.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✅ Flowchart berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_training_pipeline_architecture()

