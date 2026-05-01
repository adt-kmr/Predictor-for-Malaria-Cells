
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_arch():
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.axis('off')
    
    layers = [
        "Input (64x64x3)",
        "Conv2D (32) + ReLU",
        "MaxPooling2D (2x2)",
        "Conv2D (64) + ReLU",
        "MaxPooling2D (2x2)",
        "Conv2D (128) + ReLU",
        "MaxPooling2D (2x2)",
        "Flatten",
        "Dense (128) + ReLU",
        "Dropout (0.5) (MC)",
        "Dense (1) + Sigmoid"
    ]
    
    y = list(range(len(layers), 0, -1))
    
    for i, layer in enumerate(layers):
        curr_y = y[i] * 1.5
        box = patches.FancyBboxPatch((0.5, curr_y), 4, 1, 
                                facecolor='#add8e6', edgecolor='black', 
                                boxstyle="round,pad=0.1", linewidth=2)
        ax.add_patch(box)
        ax.text(2.5, curr_y + 0.5, layer, 
                fontsize=12, weight='bold', ha='center', va='center')
        
        if i < len(layers) - 1:
            ax.annotate('', xy=(2.5, curr_y - 0.5), xytext=(2.5, curr_y),
                        arrowprops={'facecolor': 'black', 'shrink': 0.05, 'width': 2, 'headwidth': 8})
            
    plt.xlim(0, 5)
    plt.ylim(0, len(layers)*1.5 + 2)
    plt.tight_layout()
    plt.savefig('reports/model_architecture.png', bbox_inches='tight')

if __name__ == "__main__":
    generate_arch()
    print("Generated reports/model_architecture.png")
