import nbformat
import os

def create_eda_notebook():
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell("# 01. EDA and Preprocessing\n- **Rubric 2**: Complete EDA Notebook\n- Explores dataset, class balance, pixel intensity, and handles augmentation."))
    
    code1 = """import os, cv2, random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator

sns.set_style('whitegrid')
os.makedirs('../reports/eda_figures', exist_ok=True)
data_dir = '../cell_images'
cat = ['Parasitized', 'Uninfected']
"""
    nb.cells.append(nbformat.v4.new_code_cell(code1))

    code2 = """# 1. Dataset summary
counts = {}
for c in cat:
    path = os.path.join(data_dir, c)
    if os.path.exists(path):
        counts[c] = len([f for f in os.listdir(path) if f.endswith('.png')])
    else: counts[c] = 0

print("Dataset Summary:", counts)
plt.figure(figsize=(6,4))
sns.barplot(x=list(counts.keys()), y=list(counts.values()), palette=['red', 'green'])
plt.title("Class Balance")
plt.ylabel("Number of Images")
plt.savefig('../reports/eda_figures/class_balance.png')
plt.show()"""
    nb.cells.append(nbformat.v4.new_code_cell(code2))

    code3 = """# 2. Grid of 5x2 sample images
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, c in enumerate(cat):
    path = os.path.join(data_dir, c)
    if os.path.exists(path):
        files = glob.glob(path + '/*.png')[:5] if 'glob' in globals() else [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.png')][:5]
        for j, f in enumerate(files):
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            axes[i, j].imshow(img)
            axes[i, j].set_title(c)
            axes[i, j].axis('off')
plt.tight_layout()
plt.savefig('../reports/eda_figures/sample_grid.png')
plt.show()"""
    nb.cells.append(nbformat.v4.new_code_cell(code3))
    
    code4 = """# 3, 4, 5. Sizes, Intensity, Blur
p_files = [os.path.join(data_dir, 'Parasitized', f) for f in os.listdir(os.path.join(data_dir, 'Parasitized')) if f.endswith('.png')][:1000]
u_files = [os.path.join(data_dir, 'Uninfected', f) for f in os.listdir(os.path.join(data_dir, 'Uninfected')) if f.endswith('.png')][:1000]

def get_stats(files):
    sizes, means, blurs = [], [], []
    for f in files:
        img = cv2.imread(f)
        sizes.append(img.shape[:2])
        means.append(np.mean(img))
        blurs.append(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return np.array(sizes), np.array(means), np.array(blurs)

print("Analyzing pixel stats...")
p_sz, p_mn, p_bl = get_stats(p_files)
u_sz, u_mn, u_bl = get_stats(u_files)

plt.figure()
sns.histplot(p_mn, color='red', alpha=0.5, label='Parasitized')
sns.histplot(u_mn, color='green', alpha=0.5, label='Uninfected')
plt.title("Pixel Intensity Distribution")
plt.legend()
plt.savefig('../reports/eda_figures/pixel_intensity.png')
plt.show()

plt.figure()
sns.histplot(p_bl, color='red', alpha=0.5, label='Parasitized')
sns.histplot(u_bl, color='green', alpha=0.5, label='Uninfected')
plt.title("Expected Sharpness (Laplacian Variance)")
plt.legend()
plt.savefig('../reports/eda_figures/blur_score.png')
plt.show()
"""
    nb.cells.append(nbformat.v4.new_code_cell(code4))

    code5 = """# 6. Data Split Table
total = sum(counts.values())
train_ct = int(total * 0.8)
val_ct = int(total * 0.1)
test_ct = total - train_ct - val_ct
print(f"Train/Val/Test Split (80/10/10)")
print(f"Train: {train_ct} | Val: {val_ct} | Test: {test_ct}")
"""
    nb.cells.append(nbformat.v4.new_code_cell(code5))

    code6 = """# 7. Augmentation Preview
datagen = ImageDataGenerator(rotation_range=20, zoom_range=0.15, horizontal_flip=True, brightness_range=[0.8,1.2], shear_range=0.15, width_shift_range=0.1)
sample_img = cv2.imread(p_files[0])
sample_img = cv2.cvtColor(sample_img, cv2.COLOR_BGR2RGB)
img_exp = np.expand_dims(sample_img, 0)
aug_iter = datagen.flow(img_exp, batch_size=1)

fig, ax = plt.subplots(1, 7, figsize=(20, 3))
ax[0].imshow(sample_img); ax[0].set_title('Original'); ax[0].axis('off')
for i in range(1, 7):
    ax[i].imshow(next(aug_iter)[0].astype(np.uint8))
    ax[i].set_title(f'Aug {i}')
    ax[i].axis('off')
plt.savefig('../reports/eda_figures/augmentation_preview.png')
plt.show()"""
    nb.cells.append(nbformat.v4.new_code_cell(code6))
    
    with open('notebooks/01_EDA_and_Preprocessing.ipynb', 'w') as f:
        nbformat.write(nb, f)

if __name__ == '__main__':
    os.makedirs('notebooks', exist_ok=True)
    create_eda_notebook()
    print("Created notebooks/01_EDA_and_Preprocessing.ipynb")
