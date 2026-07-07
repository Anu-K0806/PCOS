import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse
import numpy as np

# Create figure with large size for high quality
fig, ax = plt.subplots(1, 1, figsize=(24, 14))
ax.set_xlim(0, 24)
ax.set_ylim(0, 14)
ax.axis('off')

# Define colors
colors = {
    'blue': '#4A90E2',
    'orange': '#F5A623',
    'red': '#D0021B',
    'green': '#7ED321',
    'yellow': '#F8E71C',
    'pink': '#FF69B4',
    'purple': '#9013FE',
    'light_blue': '#87CEEB',
    'gray': '#CCCCCC',
    'white': '#FFFFFF',
    'light_green': '#90EE90',
    'light_yellow': '#FFFACD'
}

# Helper function to add text box
def add_text_box(ax, x, y, width, height, text, color, text_color='black', 
                 shape='rounded', fontsize=9, bold=False, align='center'):
    if shape == 'rounded':
        box = FancyBboxPatch((x-width/2, y-height/2), width, height,
                           boxstyle="round,pad=0.1", 
                           facecolor=color, edgecolor='black', linewidth=1.5)
    elif shape == 'rect':
        box = Rectangle((x-width/2, y-height/2), width, height,
                      facecolor=color, edgecolor='black', linewidth=1.5)
    elif shape == 'diamond':
        box = mpatches.RegularPolygon((x, y), 4, radius=width/2,
                                    orientation=np.pi/4,
                                    facecolor=color, edgecolor='black', linewidth=1.5)
    elif shape == 'circle':
        box = Circle((x, y), width/2, facecolor=color, edgecolor='black', linewidth=1.5)
    elif shape == 'oval':
        box = Ellipse((x, y), width, height, facecolor=color, edgecolor='black', linewidth=1.5)
    
    ax.add_patch(box)
    
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha=align, va='center', fontsize=fontsize, 
           color=text_color, weight=weight, wrap=True)

# Helper function to add arrow
def add_arrow(ax, x1, y1, x2, y2, color='black', style='->', linewidth=1.5):
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle=style, color=color, linewidth=linewidth,
                           connectionstyle="arc3,rad=0")
    ax.add_patch(arrow)

# Helper function to add curved arrow
def add_curved_arrow(ax, x1, y1, x2, y2, color='black', rad=0.3, linewidth=1.5):
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->', color=color, linewidth=linewidth,
                           connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(arrow)

# Section headers
add_text_box(ax, 2, 13, 3.5, 0.6, 'Data Collection', colors['blue'], 
            'white', 'rect', 12, True)
add_text_box(ax, 7, 13, 3.5, 0.6, 'Image Processing', colors['orange'], 
            'white', 'rect', 12, True)
add_text_box(ax, 12, 13, 3.5, 0.6, 'Clinical Data Processing', colors['light_green'], 
            'black', 'rect', 12, True)
add_text_box(ax, 17, 13, 3.5, 0.6, 'Classifier Unit', colors['blue'], 
            'white', 'rect', 12, True)
add_text_box(ax, 21.5, 13, 3.5, 0.6, 'Diagnosis Output', colors['red'], 
            'white', 'rect', 12, True)
add_text_box(ax, 21.5, 2, 3.5, 0.6, 'Gemini AI Assistant', colors['green'], 
            'white', 'rect', 12, True)

# ========== DATA COLLECTION SECTION ==========
# Start
add_text_box(ax, 2, 11.5, 0.8, 0.5, 'Start', colors['yellow'], 
            'black', 'oval', 9, True)

# USG Image
add_text_box(ax, 2, 10.5, 1.2, 0.6, 'USG\nImage', colors['pink'], 
            'black', 'rounded', 9)

# PCOS Image Library
add_text_box(ax, 2, 9.3, 1.5, 0.6, 'PCOS image\nLibrary', colors['blue'], 
            'white', 'rounded', 9)

# Clinical Data Input (NEW)
add_text_box(ax, 2, 8, 1.5, 0.6, 'Clinical Data\nInput', colors['light_green'], 
            'black', 'rounded', 9, True)

# ========== IMAGE PROCESSING SECTION ==========
# Resizing/Filtering
add_text_box(ax, 7, 10.5, 1.5, 0.6, 'Resizing/\nFiltering', colors['gray'], 
            'black', 'rounded', 9)

# Image Preprocessing
add_text_box(ax, 7, 9.3, 1.5, 0.6, 'Image\nPreprocessing', colors['gray'], 
            'black', 'rounded', 9)

# Data Augmentation
add_text_box(ax, 7, 8, 1.5, 0.6, 'Data\nAugmentation', colors['pink'], 
            'black', 'rounded', 9)

# Generator Discriminator (GAN)
add_text_box(ax, 7, 6.8, 1.2, 0.8, 'Generator\nDiscriminator', colors['yellow'], 
            'black', 'diamond', 9)

# ========== CLINICAL DATA PROCESSING SECTION (NEW) ==========
# Clinical Data Preprocessing
add_text_box(ax, 12, 10.5, 1.8, 0.6, 'Clinical Data\nPreprocessing', colors['light_green'], 
            'black', 'rounded', 9)

# Feature Extraction
add_text_box(ax, 12, 9.3, 1.5, 0.6, 'Feature\nExtraction', colors['light_green'], 
            'black', 'rounded', 9)

# Feature Scaling
add_text_box(ax, 12, 8, 1.5, 0.6, 'Feature\nScaling', colors['light_green'], 
            'black', 'rounded', 9)

# Clinical Features
add_text_box(ax, 12, 6.8, 1.5, 0.6, 'Clinical\nFeatures', colors['light_green'], 
            'black', 'rounded', 9)

# ========== CLASSIFIER UNIT SECTION ==========
# CNN Network
add_text_box(ax, 17, 11, 1.5, 0.6, 'CNN\nNetwork', colors['blue'], 
            'white', 'rounded', 9, True)

# Sample Labelling
add_text_box(ax, 17, 9.8, 1.5, 0.6, 'SAMPLE\nLABELLING', colors['white'], 
            'black', 'rect', 9, True)

# Training Data 80%
add_text_box(ax, 17, 8.5, 1.5, 0.6, 'Training Data\n80%', colors['green'], 
            'black', 'rounded', 9)

# Proposed Classifier (Random Forest)
add_text_box(ax, 17, 7.2, 1.8, 0.6, 'Proposed Classifier\n(Random Forest)', colors['purple'], 
            'white', 'rounded', 9)

# Testing Data 20%
add_text_box(ax, 17, 5.8, 1.5, 0.6, 'Testing Data\n20%', colors['blue'], 
            'white', 'rounded', 9)

# Ultrasound Scan Sample Training/Validation/Test
add_text_box(ax, 17, 4.5, 2.2, 0.6, 'Ultrasound Scan Sample\nTraining/Validation/Test', 
            colors['yellow'], 'black', 'rounded', 9)

# ========== DIAGNOSIS OUTPUT SECTION ==========
# Export Sample + Domain Knowledge
add_text_box(ax, 21.5, 11, 2, 0.6, 'Export Sample +\nDomain Knowledge\n(Feature Importance)', 
            colors['red'], 'white', 'rounded', 8)

# Update Sample Library
add_text_box(ax, 21.5, 9.5, 1.8, 0.6, 'Update sample\nLibrary', colors['light_blue'], 
            'black', 'rounded', 9)

# GEMINI AI
add_text_box(ax, 21.5, 7.5, 1.2, 1.2, 'GEMINI\nAI', colors['pink'], 
            'white', 'circle', 11, True)

# PCOS Ovaries
add_text_box(ax, 19.5, 6, 1, 0.5, 'PCOS\nOvaries', colors['light_blue'], 
            'black', 'circle', 8)

# ABNORMAL
add_text_box(ax, 19.5, 5.2, 1, 0.5, 'ABNORMAL', colors['yellow'], 
            'black', 'circle', 8)

# NORMAL
add_text_box(ax, 23.5, 6, 1, 0.5, 'NORMAL', colors['green'], 
            'black', 'circle', 8)

# ========== GEMINI AI ASSISTANT SECTION ==========
# Visual Explanation and Q&A Interface
add_text_box(ax, 21.5, 3.5, 2.2, 0.8, 'Visual Explanation and\nQ&A Interface\n• Medical guidance\n• Result Interpretation', 
            colors['yellow'], 'black', 'rounded', 9)

# STOP
add_text_box(ax, 21.5, 1.5, 0.8, 0.5, 'STOP', colors['light_blue'], 
            'black', 'oval', 9, True)

# ========== ARROWS - DATA COLLECTION ==========
add_arrow(ax, 2, 11.2, 2, 10.8)
add_arrow(ax, 2, 10.2, 2, 9.6)

# ========== ARROWS - IMAGE PROCESSING ==========
add_arrow(ax, 2.6, 10.5, 6.2, 10.5)
add_arrow(ax, 7, 10.2, 7, 9.6)
add_arrow(ax, 2.6, 9.3, 6.2, 9.3)
add_arrow(ax, 7, 9, 7, 8.3)
add_arrow(ax, 2.6, 8, 6.2, 8)
add_arrow(ax, 7, 7.7, 7, 7.2)

# Loop back arrow from Generator Discriminator
add_curved_arrow(ax, 6.4, 6.8, 6.4, 9.6, colors['red'], -0.5, 2)
ax.text(5.5, 8.2, 'NO', fontsize=9, color=colors['red'], weight='bold')

# ========== ARROWS - CLINICAL DATA PROCESSING (NEW) ==========
add_arrow(ax, 2.6, 8, 11.1, 10.5, colors['green'], '->', 2)
add_arrow(ax, 12, 10.2, 12, 9.6)
add_arrow(ax, 12, 9, 12, 8.3)
add_arrow(ax, 12, 7.7, 12, 7.2)

# ========== ARROWS - CLASSIFIER UNIT ==========
add_arrow(ax, 7.6, 6.8, 16.1, 11, colors['green'], '->', 2)
ax.text(12, 9, 'YES', fontsize=9, color=colors['green'], weight='bold', 
        bbox=dict(boxstyle='round', facecolor='white', edgecolor='green', linewidth=2))

add_arrow(ax, 17, 10.7, 17, 10.1)
add_arrow(ax, 17, 9.5, 17, 8.8)
add_arrow(ax, 17, 8.2, 17, 7.5)
add_arrow(ax, 7.6, 9.3, 16.1, 5.8, colors['blue'], '->', 2)
add_arrow(ax, 17, 6.9, 17, 4.8)
add_arrow(ax, 17, 4.2, 17, 4.2)

# ========== ARROWS - DIAGNOSIS OUTPUT ==========
add_arrow(ax, 17.8, 11, 20.5, 11)
add_arrow(ax, 21.5, 10.7, 21.5, 9.8)
add_arrow(ax, 17, 4.2, 20.3, 7.5)
add_arrow(ax, 20.9, 7.5, 20.5, 6.3)
add_arrow(ax, 20.5, 5.8, 20.5, 5.5)
add_arrow(ax, 22.1, 7.5, 23, 6.3)
add_arrow(ax, 20.5, 5.8, 20.5, 9.8)
add_arrow(ax, 19.5, 5.5, 20.5, 9.8)

# ========== ARROWS - GEMINI AI ASSISTANT ==========
add_arrow(ax, 21.5, 6.3, 21.5, 3.9)
add_arrow(ax, 21.5, 2.7, 21.5, 1.8)

# ========== ARROWS - FUSION POINT (NEW) ==========
# Clinical features to Random Forest
add_arrow(ax, 12.8, 6.8, 16.1, 7.2, colors['green'], '->', 2)

# Clinical features to Fusion Layer (if needed, can add explicit fusion node)
# For now, showing both image and clinical data feeding into classifier

# Add title
ax.text(12, 13.5, 'PCOS Diagnosis System Architecture with Clinical Data Integration', 
       ha='center', va='bottom', fontsize=16, weight='bold')

# Add legend
legend_elements = [
    mpatches.Patch(facecolor=colors['blue'], label='Image Data'),
    mpatches.Patch(facecolor=colors['light_green'], label='Clinical Data'),
    mpatches.Patch(facecolor=colors['yellow'], label='Processing/Decision'),
    mpatches.Patch(facecolor=colors['green'], label='Training Data'),
    mpatches.Patch(facecolor=colors['red'], label='Output'),
    mpatches.Patch(facecolor=colors['pink'], label='AI Component')
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=10, framealpha=0.9)

plt.tight_layout()
plt.savefig('PCOS_Architecture_Diagram.png', dpi=300, bbox_inches='tight', 
           facecolor='white', edgecolor='none')
plt.savefig('PCOS_Architecture_Diagram.pdf', bbox_inches='tight', 
           facecolor='white', edgecolor='none')
print("Architecture diagram saved as:")
print("  - PCOS_Architecture_Diagram.png")
print("  - PCOS_Architecture_Diagram.pdf")

