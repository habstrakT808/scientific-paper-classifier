#!/usr/bin/env python3
"""
Script to generate Text Preprocessing Pipeline flowchart
Shows each step with input/output examples
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import os

def create_preprocessing_flowchart():
    """Create flowchart showing text preprocessing pipeline"""
    
    # Create figure with better proportions
    fig, ax = plt.subplots(figsize=(18, 14))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 13.5)
    ax.axis('off')
    
    # Define colors - more professional palette
    box_color = '#1E88E5'  # Blue
    box_edge = '#1565C0'   # Darker blue for edge
    arrow_color = '#424242'  # Dark gray
    input_bg = '#FAFAFA'    # Light gray
    input_border = '#BDBDBD' # Medium gray
    output_bg = '#E8F5E9'    # Light green
    output_border = '#66BB6A' # Medium green
    
    # Center position for main flow
    center_x = 6
    
    # Define positions for each step (x, y, width, height)
    # Better spacing: 1.8 units between steps
    step_spacing = 1.8
    step_width = 2.0
    step_height = 0.9
    start_y = 11.5
    
    steps = [
        {
            'name': 'Raw Text',
            'y': start_y,
            'input': 'Deep Learning for\nNatural Language\nProcessing (NLP)',
            'output': None
        },
        {
            'name': 'Lowercase',
            'y': start_y - step_spacing,
            'input': 'Deep Learning for\nNatural Language\nProcessing (NLP)',
            'output': 'deep learning for\nnatural language\nprocessing (nlp)'
        },
        {
            'name': 'Remove\nSpecial Chars',
            'y': start_y - 2*step_spacing,
            'input': 'deep learning for\nnatural language\nprocessing (nlp)',
            'output': 'deep learning for\nnatural language\nprocessing nlp'
        },
        {
            'name': 'Tokenize',
            'y': start_y - 3*step_spacing,
            'input': 'deep learning for\nnatural language\nprocessing nlp',
            'output': '["deep", "learning",\n"for", "natural",\n"language", ...]'
        },
        {
            'name': 'Remove\nStopwords',
            'y': start_y - 4*step_spacing,
            'input': '["deep", "learning",\n"for", "natural", ...]',
            'output': '["deep", "learning",\n"natural", "language", ...]'
        },
        {
            'name': 'Lemmatize',
            'y': start_y - 5*step_spacing,
            'input': '["deep", "learning",\n"natural", "language", ...]',
            'output': '["deep", "learn",\n"natural", "language", ...]'
        }
    ]
    
    # Draw boxes and arrows with better alignment
    example_box_width = 2.6
    example_box_height = step_height + 0.5
    gap_between = 0.4  # Gap between main box and example boxes
    
    for i, step in enumerate(steps):
        x = center_x
        y = step['y']
        w = step_width
        h = step_height
        
        # Draw main box with better styling
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                            boxstyle="round,pad=0.12", 
                            facecolor=box_color, 
                            edgecolor=box_edge,
                            linewidth=2.5,
                            zorder=3)
        ax.add_patch(box)
        
        # Add step name with better formatting
        ax.text(x, y, step['name'], 
               ha='center', va='center',
               fontsize=12, fontweight='bold', color='white',
               zorder=4)
        
        # Draw input example box (on the left)
        if step['input']:
            input_x = x - w/2 - gap_between - example_box_width/2
            input_box = FancyBboxPatch((input_x - example_box_width/2, y - example_box_height/2), 
                                      example_box_width, example_box_height,
                                      boxstyle="round,pad=0.08",
                                      facecolor=input_bg,
                                      edgecolor=input_border,
                                      linewidth=2,
                                      zorder=2)
            ax.add_patch(input_box)
            
            # Input label
            ax.text(input_x, y + example_box_height/2 - 0.2, 'Input', 
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#424242')
            
            # Input text
            ax.text(input_x, y - 0.1, step['input'],
                   ha='center', va='top',
                   fontsize=9, color='#212121',
                   family='monospace',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
        
        # Draw output example box (on the right)
        if step['output']:
            output_x = x + w/2 + gap_between + example_box_width/2
            output_box = FancyBboxPatch((output_x - example_box_width/2, y - example_box_height/2), 
                                       example_box_width, example_box_height,
                                       boxstyle="round,pad=0.08",
                                       facecolor=output_bg,
                                       edgecolor=output_border,
                                       linewidth=2,
                                       zorder=2)
            ax.add_patch(output_box)
            
            # Output label
            ax.text(output_x, y + example_box_height/2 - 0.2, 'Output', 
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#2E7D32')
            
            # Output text
            ax.text(output_x, y - 0.1, step['output'],
                   ha='center', va='top',
                   fontsize=9, color='#1B5E20',
                   family='monospace',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
        
        # Draw vertical arrow from previous step (except for first step)
        if i > 0:
            prev_y = steps[i-1]['y'] - h/2
            curr_y = y + h/2
            
            arrow = FancyArrowPatch((x, prev_y), (x, curr_y),
                                   arrowstyle='->', 
                                   mutation_scale=25,
                                   color=arrow_color,
                                   linewidth=3,
                                   zorder=1)
            ax.add_patch(arrow)
        
        # Draw horizontal arrows to input/output boxes
        if step['input']:
            # Arrow from input box to main box
            # input_x already defined above
            arrow_in = FancyArrowPatch((input_x + example_box_width/2, y), (x - w/2, y),
                                      arrowstyle='->',
                                      mutation_scale=20,
                                      color=arrow_color,
                                      linewidth=2,
                                      zorder=2,
                                      alpha=0.7)
            ax.add_patch(arrow_in)
        
        if step['output']:
            # Arrow from main box to output box
            arrow_out = FancyArrowPatch((x + w/2, y), (output_x - example_box_width/2, y),
                                       arrowstyle='->',
                                       mutation_scale=20,
                                       color=arrow_color,
                                       linewidth=2,
                                       zorder=2,
                                       alpha=0.7)
            ax.add_patch(arrow_out)
    
    # Add title with better positioning
    fig.suptitle('Text Preprocessing Pipeline for Scientific Papers',
                fontsize=20, fontweight='bold', y=0.98,
                color='#212121')
    
    # Add subtitle
    ax.text(center_x, 12.8, 'Step-by-step transformation of raw text into machine learning-ready format',
           ha='center', va='center',
           fontsize=12, style='italic', color='#616161')
    
    # Add legend/note at the bottom with better styling
    note_text = "Each step transforms the text to prepare it for machine learning models.\n" \
               "The pipeline ensures consistent, clean, and normalized text representation."
    note_box = FancyBboxPatch((center_x - 4, 0.3), 8, 0.6,
                             boxstyle="round,pad=0.15",
                             facecolor='#FFFDE7',
                             edgecolor='#FBC02D',
                             linewidth=2,
                             zorder=1)
    ax.add_patch(note_box)
    
    ax.text(center_x, 0.6, 'Note:', 
           ha='center', va='top',
           fontsize=11, fontweight='bold', color='#F57F17')
    ax.text(center_x, 0.4, note_text,
           ha='center', va='top',
           fontsize=10, style='italic', color='#424242')
    
    # Save figure with high quality
    os.makedirs('images', exist_ok=True)
    output_path = 'images/preprocessing_pipeline.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✅ Flowchart berhasil disimpan ke: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_preprocessing_flowchart()

