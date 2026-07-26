import nbformat
import os

def create_uncertainty_notebook():
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell("# 05. Uncertainty Analysis via MC Dropout\n- **Novelty 1**: Monte Carlo Dropout for estimating epistemic uncertainty.\n- Calculate clinical triage thresholds."))
    
    code1 = """import os, sys, json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from scipy.stats import pearsonr

sys.path.append(os.path.abspath('..'))
from src.mc_dropout import mc_dropout_predict, get_triage_zone
from src.gradcam import generate_gradcam, overlay_gradcam

model = tf.keras.models.load_model('../models/best_model.h5')
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
# Reusing validation set as 'test set' approximation due to limited dataset splits here
test_gen = datagen.flow_from_directory('../cell_images', target_size=(64, 64), batch_size=64, class_mode='binary', subset='validation', shuffle=False)

test_images, test_labels = [], []
filepaths = test_gen.filepaths
for i in range(len(test_gen)):
    imgs, lbls = test_gen[i]
    test_images.extend(imgs)
    test_labels.extend(lbls)
test_images = np.array(test_images)
test_labels = np.array(test_labels)

mean_preds, uncertainty = mc_dropout_predict(model, test_images, n_passes=20) # 20 for speed, usually 50
pred_labels = (mean_preds > 0.5).astype(int).flatten()
confidence = np.where(mean_preds < 0.5, 1 - mean_preds, mean_preds).flatten()
uncertainty = uncertainty.flatten()
correct = (pred_labels == test_labels).astype(int)
"""
    nb.cells.append(nbformat.v4.new_code_cell(code1))

    code2 = """# B) Gather results
results = pd.DataFrame({
    'image_path': filepaths,
    'true_label': test_labels,
    'pred_label': pred_labels,
    'confidence': np.round(confidence, 6),
    'uncertainty': np.round(uncertainty, 6),
    'correct': correct
})
os.makedirs('../results', exist_ok=True)
results.to_csv('../results/uncertainty_results.csv', index=False)
print("Saved uncertainty results.")

# C) Calibrate Thresholds
# Search tau_low where accuracy >= 97%
tmp = results.sort_values(by='uncertainty')
tau_low = 0.01
tau_high = 0.05

for t in np.linspace(0, tmp['uncertainty'].max(), 100):
    subset = tmp[tmp['uncertainty'] <= t]
    if len(subset) > 0 and subset['correct'].mean() < 0.97:
        tau_low = t
        break

for t in np.linspace(tau_low, tmp['uncertainty'].max(), 100):
    subset = tmp[tmp['uncertainty'] >= t]
    if len(subset) > 0 and subset['correct'].mean() < 0.85:
        tau_high = t
        break

# Ensure tau_high > tau_low to guarantee a non-empty YELLOW zone
if tau_high <= tau_low:
    tau_high = tmp[tmp['uncertainty'] > tau_low]['uncertainty'].median()

th = {'tau_low': float(tau_low), 'tau_high': float(tau_high)}
with open('../results/triage_thresholds.json', 'w') as f:
    json.dump(th, f)
print(f"Thresholds Calibrated: {th}")
"""
    nb.cells.append(nbformat.v4.new_code_cell(code2))

    code3 = """# D) Triage Protocol
def assign_zone(u):
    if u < tau_low: return 'GREEN'
    elif u < tau_high: return 'YELLOW'
    else: return 'RED'

results['zone'] = results['uncertainty'].apply(assign_zone)

summary = results.groupby('zone').agg(
    Count=('image_path', 'count'),
    Accuracy=('correct', 'mean'),
    Avg_Uncertainty=('uncertainty', 'mean')
).reset_index()
summary['%_of_test_set'] = summary['Count'] / len(results) * 100
print(summary.to_markdown(index=False))
"""
    nb.cells.append(nbformat.v4.new_code_cell(code3))

    code4 = """# E) Visualizations
# 1. KDE Plot
plt.figure()
sns.kdeplot(data=results, x='uncertainty', hue='correct', fill=True, common_norm=False, palette=['red', 'green'])
plt.title("Uncertainty Distribution by Correctness")
plt.savefig('../reports/uncertainty_distribution.png')
plt.show()

# 2. Confidence vs Accuracy (Expected Calibration Error)
bins = np.linspace(0.5, 1.0, 10)
results['bin'] = pd.cut(results['confidence'], bins)
calib = results.groupby('bin').agg(Expected_Acc=('confidence', 'mean'), Actual_Acc=('correct', 'mean'), Count=('correct', 'count')).dropna()
ece = np.average(np.abs(calib['Expected_Acc'] - calib['Actual_Acc']), weights=calib['Count'])

plt.figure()
plt.plot(calib['Expected_Acc'], calib['Actual_Acc'], marker='o')
plt.plot([0.5, 1.0], [0.5, 1.0], 'r--')
plt.title(f"Calibration Curve (ECE={ece:.4f})")
plt.xlabel("Confidence")
plt.ylabel("Accuracy")
plt.savefig('../reports/confidence_vs_accuracy.png')
plt.show()

# 3. Triage Pie Chart
plt.figure()
colors = {'GREEN': '#abdda4', 'YELLOW': '#ffffbf', 'RED': '#d7191c'}
plt.pie(summary['Count'], labels=summary['zone'], autopct='%1.1f%%', colors=[colors[z] for z in summary['zone']])
plt.title("Triage Zone Distribution")
plt.savefig('../reports/triage_pie_chart.png')
plt.show()

# 4. Scatter Plot
plt.figure()
sns.scatterplot(data=results, x='confidence', y='uncertainty', hue='correct', palette=['red', 'green'])
plt.axhline(tau_low, color='yellow', linestyle='--')
plt.axhline(tau_high, color='red', linestyle='--')
plt.title("Uncertainty vs Confidence")
plt.savefig('../reports/uncertainty_scatter.png')
plt.show()
"""
    nb.cells.append(nbformat.v4.new_code_cell(code4))

    code5 = """# 5. Uncertain Cases Grad-CAM Grid
red_cases = results[results['zone'] == 'RED'].head(9)
last_conv_layer = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)][-1].name

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for i, (idx, row) in enumerate(red_cases.iterrows()):
    orig_idx = results.index.get_loc(idx)
    img = test_images[orig_idx]
    heatmap = generate_gradcam(model, np.expand_dims(img, 0), last_conv_layer)
    overlay = overlay_gradcam(img, heatmap)
    
    r, c = i // 3, i % 3
    axes[r, c].imshow(overlay)
    axes[r, c].set_title(f"True:{row['true_label']} Pred:{row['pred_label']}\\nUncert:{row['uncertainty']:.3f}")
    axes[r, c].axis('off')
    if i >= 8: break

plt.tight_layout()
plt.savefig('../reports/uncertain_cases_gradcam.png')
plt.show()

# F) Summary
red_errors = len(results[(results['zone'] == 'RED') & (results['correct'] == 0)])
total_errors = len(results[results['correct'] == 0])

print(f"\\nFinal Stats:")
print(f"ECE Score: {ece:.4f}")
print(f"% Errors in RED Zone: {red_errors / total_errors * 100 if total_errors else 0:.1f}%")
corr, _ = pearsonr(results['uncertainty'], (1 - results['correct']))
print(f"Pearson Correlation (Uncertainty vs Error): {corr:.4f}")
"""
    nb.cells.append(nbformat.v4.new_code_cell(code5))
    
    with open('notebooks/05_Uncertainty_Analysis.ipynb', 'w') as f:
        nbformat.write(nb, f)

if __name__ == '__main__':
    create_uncertainty_notebook()
    print("Created notebooks/05_Uncertainty_Analysis.ipynb")
