import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def create_flow_diagram(output_path="reports/flow_diagram.png"):
    fig, ax = plt.subplots(figsize=(14, 20))
    ax.axis('off')

    stages = [
        ("Raw Cell Images", "#E1F5FE"),
        ("EDA & Dataset Analysis", "#B3E5FC"),
        ("Preprocessing & Augmentation", "#81D4FA"),
        ("Train/Val/Test Split", "#4FC3F7"),
        ("CNN Architecture", "#29B6F6"),
        ("Model Training", "#03A9F4"),
        ("Hyperparameter Tuning", "#039BE5"),
        ("Evaluation (Accuracy/F1/AUC)", "#0288D1"),
        ("Grad-CAM + LIME + SHAP", "#0277BD"),
        ("Uncertainty Estimation", "#01579B"),
        ("Clinical Triage", "#00ACC1"),
        ("Deployment (Gradio App)", "#00838F")
    ]

    total = len(stages)
    box_width = 0.6
    box_height = 0.8
    y_start = 18

    for i, (label, color) in enumerate(stages):
        y = y_start - i * 1.5
        box = patches.FancyBboxPatch((0.2, y), box_width, box_height, 
                                facecolor=color, edgecolor='black', 
                                boxstyle="round,pad=0.1", linewidth=2)
        ax.add_patch(box)
        ax.text(0.5, y + box_height / 2, label, 
                fontsize=14, weight='bold', ha='center', va='center',
                color='black' if i < 8 else 'white')
        
        # Add arrow
        if i < total - 1:
            ax.annotate('', xy=(0.5, y), xytext=(0.5, y + box_height - 1.5),
                        arrowprops={'facecolor': 'black', 'width': 3, 'headwidth': 10, 'shrink': 0.0})

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.xlim(0, 1)
    plt.ylim(0, 19)
    plt.title("Malaria Cell Classification Pipeline Flow Diagram", fontsize=18, weight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Flow diagram saved to {output_path}")

if __name__ == "__main__":
    create_flow_diagram()
