


<div align="center">

<img src="Images/MalariaClassifierArtImage.png" width="200" alt="Malaria CNN Classifier Logo" />

# Malaria Cell Classifier

### CNN-Predictor with LIME, Grad-CAM, and Clinical Triage

<p align="center">
A Deep Learning Diagnostic Support System for Malaria Detection with Epistemic Uncertainty Estimation and Explainable AI.
</p>

<p align="center">
  <a href="Notebooks/01_EDA_and_Preprocessing.ipynb"><b>EDA Notebook</b></a> •
  <a href="Notebooks/02_Model_Training.ipynb"><b>Model Training</b></a> •
  <a href="Notebooks/03_Evaluation.ipynb"><b>Evaluation</b></a> •
  <a href="Notebooks/04_XAI.ipynb"><b>XAI</b></a> •
  <a href="Notebooks/05_Uncertainty_Analysis.ipynb"><b>Uncertainty</b></a>
</p>

---

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.14-D00000?logo=keras&logoColor=white)
![XAI](https://img.shields.io/badge/XAI-LIME%20%26%20GradCAM-brightgreen)
![MC Dropout](https://img.shields.io/badge/Uncertainty-MC%20Dropout-blueviolet)
![Edge AI](https://img.shields.io/badge/Edge-TFLite-success)
![Open Source](https://img.shields.io/badge/Open-Source-brightgreen)

</div>

[malaria demo (1).webm](https://github.com/user-attachments/assets/eb0d2a65-f48c-4d8c-8cf5-a2960366d8a0)


---

# What is Malaria Cell Classifier?

Malaria Cell Classifier is a deep learning diagnostic support system for detecting malaria parasites in thin blood smear images. It features a custom CNN architecture fine-tuned for medical image classification, Monte Carlo (MC) Dropout for **epistemic uncertainty estimation**, and two complementary Explainable AI (XAI) techniques — **Grad-CAM** and **LIME** — for clinical interpretability.

Unlike a black-box classifier, this system outputs a **clinical triage status** (Green/Yellow/Red) alongside each prediction, enabling pathologists to prioritize ambiguous or high-risk cases for manual review.

```mermaid
flowchart TD
    A[🩸 Blood Smear Image] --> B[📐 Preprocessing<br/>64x64 · Normalize]
    B --> C[🧠 Custom CNN<br/>3 Conv Blocks · GAP · Dropout]
    C --> D{Inference}
    D --> E[🟢 GREEN<br/>High Confidence · Auto-report]
    D --> F[🟡 YELLOW<br/>Borderline · Second Opinion]
    D --> G[🔴 RED<br/>High Uncertainty · Mandatory Review]
    D --> H[🔍 Grad-CAM Heatmap]
    D --> I[📊 LIME Explanation]
    
    style A fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px,color:#000
    style E fill:#e8f5e9,stroke:#4caf50,stroke-width:2px,color:#000
    style F fill:#fff8e1,stroke:#ffc107,stroke-width:2px,color:#000
    style G fill:#fbe9e7,stroke:#f44336,stroke-width:2px,color:#000
```

---

# Table of Contents

- [What is Malaria Cell Classifier?](#what-is-malaria-cell-classifier)
- [Why This System?](#why-this-system)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Complete Pipeline](#complete-pipeline)
- [Clinical Triage System](#clinical-triage-system)
- [Model Architecture](#model-architecture)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Explainable AI](#explainable-ai)
- [Edge Deployment](#edge-deployment)
- [Performance](#performance)
- [Benchmarking](#benchmarking)
- [Dataset](#dataset)
- [Roadmap](#roadmap)
- [Team](#team)
- [License](#license)
- [Citation](#citation)

---

# Why This System?

**Malaria** remains a leading cause of mortality globally. The World Health Organization reports over 240 million cases annually, with the heaviest burden in Sub-Saharan Africa and South Asia. Manual microscopic examination of blood smears — the gold standard for diagnosis — is:

- **Time-consuming** — A pathologist can review only 40-60 smears per day
- **Labor-intensive** — Requires specialized expertise unavailable in many regions
- **Prone to human error** — Parasite density estimation varies significantly between examiners

Existing automated approaches typically:

| Existing Approach | Limitation |
|-------------------|------------|
| Standard CNNs | Output probabilities without uncertainty, leading to over-confident misclassifications |
| Black-box classifiers | No explanation for *why* a prediction was made, reducing clinical trust |
| Threshold-based systems | Fixed confidence cutoffs with no triage escalation protocol |

**This system addresses all three gaps** by combining:

1. **MC Dropout Uncertainty** — Quantifies epistemic uncertainty, flagging cases where the model *knows it doesn't know*
2. **Grad-CAM + LIME** — Visual explanations that highlight the specific cellular regions driving the prediction
3. **Three-zone Clinical Triage** — Green/Yellow/Red protocol matching real-world clinical escalation workflows

---

# Key Features

## Custom CNN Architecture

Purpose-built for medical image classification with Global Average Pooling for interpretability.

- 3 Sequential Conv2D blocks (32 → 64 → 128 filters)
- Batch Normalization after each block for training stability
- GlobalAveragePooling2D (enables Grad-CAM)
- Dropout layers (20% conv, 40% dense) — doubles as MC Dropout at inference
- Sigmoid output for binary classification (Parasitized vs Uninfected)

---

## Monte Carlo Dropout Uncertainty

Unlike standard models that produce a single point estimate, this system runs **N stochastic forward passes** (default 50) with Dropout activated at inference:

```
mean_prediction = mean over N passes
epistemic_uncertainty = variance over N passes  (σ²)
```

This variance (σ²) becomes the basis for the clinical triage system.

---

## Three-Zone Clinical Triage

| Zone | σ² Range | Samples | Accuracy | Clinical Action |
|---|---|---|---|---|
| 🟢 GREEN | σ² < 0.0062 | 5,156 (93.6%) | 96.99% | Auto-report |
| 🟡 YELLOW | 0.0062 ≤ σ² < 0.0140 | 176 (3.2%) | 65.91% | Second opinion recommended |
| 🔴 RED | σ² ≥ 0.0140 | 178 (3.2%) | 66.29% | Mandatory expert review |

The YELLOW zone captures moderately uncertain cases, while RED captures the most extreme ambiguity cases (σ² ~ 0.0281, 3× higher than YELLOW).

---

## Explainable AI (Grad-CAM + LIME)

Two complementary XAI techniques provide both **localization** and **feature attribution**:

- **Grad-CAM** — Generates class-discriminative heatmaps highlighting which region of the cell (e.g., parasite ring, chromatin dot) drove the prediction
- **LIME** — Produces a superpixel-based feature attribution map, showing which local regions contributed positively or negatively to the decision

---

## Edge Deployment

- Model quantized to **TFLite 8-bit integer** format
- Size reduced from ~1.5 MB (float32) to **~500 KB** (int8)
- Sub-100 ms inference on ARM processors (Raspberry Pi, mobile)

---

# System Architecture

```mermaid
flowchart TD
    subgraph Input["📸 Input"]
        A["Thin Blood Smear Image<br/>64×64 pixels"]
    end

    subgraph Model["🧠 Custom CNN"]
        B[Conv2D 32 · BatchNorm · Pool · Dropout]
        C[Conv2D 64 · BatchNorm · Pool · Dropout]
        D[Conv2D 128 · BatchNorm · Pool · Dropout]
        E[Global Average Pooling]
        F[Dense 256 · Dropout]
        G[Dense 128 · Dropout]
        H[Sigmoid Output]
        
        B --> C --> D --> E --> F --> G --> H
    end

    subgraph Uncertainty["📊 MC Dropout (50 passes)"]
        I[Mean Prediction]
        J[Variance σ²]
    end

    subgraph XAI["🔍 Explainable AI"]
        K[Grad-CAM Heatmap]
        L[LIME Superpixel]
    end

    subgraph Triage["🚦 Clinical Triage"]
        M[GREEN · σ² < 0.0062 · 97% Acc]
        N[YELLOW · 0.0062 ≤ σ² < 0.014 · 66% Acc]
        O[RED · σ² ≥ 0.014 · 66% Acc]
    end

    A --> B
    H --> Uncertainty
    H --> XAI
    Uncertainty --> Triage

    style A fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px,color:#000
    style M fill:#e8f5e9,stroke:#4caf50,stroke-width:2px,color:#000
    style N fill:#fff8e1,stroke:#ffc107,stroke-width:2px,color:#000
    style O fill:#fbe9e7,stroke:#f44336,stroke-width:2px,color:#000
```

---

# Complete Pipeline

## Stage 1 — Data Acquisition & EDA

- NIH Malaria Dataset: 27,558 cell images (13,779 Parasitized + 13,779 Uninfected)
- Perfectly balanced classes — no class bias during training
- EDA reveals variance in cell shapes and staining intensity
- Parasitized cells exhibit distinct purple chromatin spots/rings (trophozoites)

**Notebook:** [`Notebooks/01_EDA_and_Preprocessing.ipynb`](Notebooks/01_EDA_and_Preprocessing.ipynb)

---

## Stage 2 — Preprocessing

- All images resized to **64×64** pixels
- Pixel intensities normalized to [0, 1]
- **80/20** train-validation split via `ImageDataGenerator`
- Augmentation: random rotations, shifts, horizontal flips

---

## Stage 3 — Model Training

- **Optimizer:** Adam (initial lr = 0.001)
- **Scheduler:** `ReduceLROnPlateau` — decays lr when validation loss stagnates
- **Callbacks:** ModelCheckpoint, EarlyStopping
- **Validation accuracy:** >95%
- **ROC-AUC:** High Area Under Curve — excellent discriminative power

**Notebook:** [`Notebooks/02_Model_Training.ipynb`](Notebooks/02_Model_Training.ipynb) / [`Notebooks/03_Evaluation.ipynb`](Notebooks/03_Evaluation.ipynb)

---

## Stage 4 — Uncertainty Calibration

- Run MC Dropout with 50 stochastic passes
- Compute mean prediction and variance (σ²)
- Calibrate thresholds:
  - `tau_low` = 0.0061585 (below which cumulative accuracy ≥ 97%)
  - `tau_high` = 0.014034 (median of uncertainties above tau_low)

**Notebook:** [`Notebooks/05_Uncertainty_Analysis.ipynb`](Notebooks/05_Uncertainty_Analysis.ipynb)

---

## Stage 5 — Explainable AI

- **Grad-CAM:** Activations from last Conv2D layer → heatmap overlay
- **LIME:** Superpixel segments → feature importance weights
- Both outputs saved for clinical validation

**Notebook:** [`Notebooks/04_XAI.ipynb`](Notebooks/04_XAI.ipynb)

---

## Stage 6 — Deployment

- Model exported as TFLite (8-bit quantized, ~500 KB)
- Gradio dashboard for interactive upload & visualization
- FastAPI REST endpoint for integration with LIMS

**Application:** [`app/gradio_app.py`](app/gradio_app.py) / [`app/api.py`](app/api.py)

---

# Clinical Triage System

The triage system is the core clinical contribution of this project. Unlike standard classifiers that report only a binary prediction, this system assigns every prediction to one of three triage zones based on the MC Dropout variance (σ²).

## Threshold Calibration

Thresholds are calibrated on the validation set (5,510 images):

1. **`tau_low`** — The uncertainty value below which cumulative classification accuracy ≥ 97%. Found by scanning from lowest to highest σ².
2. **`tau_high`** — Set to the median uncertainty of all samples above `tau_low`, ensuring a non-empty YELLOW zone.

```python
def assign_zone(u):
    if u < tau_low:     return 'GREEN'
    elif u < tau_high:  return 'YELLOW'
    else:               return 'RED'
```

## Performance Summary

| Metric | GREEN | YELLOW | RED | Overall |
|---|---|---|---|---|
| **Count** | 5,156 | 176 | 178 | 5,510 |
| **% of set** | 93.58% | 3.19% | 3.23% | 100% |
| **Accuracy** | 96.99% | 65.91% | 66.29% | 95.01% |
| **Mean σ²** | 0.000568 | 0.009482 | 0.028100 | — |
| **Total errors** | 155 | 60 | 60 | 275 |
| **Error capture** | — | 21.8% | 21.8% | 100% |

**Clinical interpretation:**

- **GREEN** (93.6% of cases) — The model is confident and accurate. These results can be auto-reported, dramatically reducing pathologist workload.
- **YELLOW** (3.2%) — The model has moderate uncertainty. The σ² here (0.0095) is ~17× higher than GREEN. These cases should receive a second opinion.
- **RED** (3.2%) — The model has the highest uncertainty (σ² = 0.0281, ~50× GREEN). These require mandatory expert human review. 21.8% of all errors are captured in this zone alone.

---

# Model Architecture

```text
┌─────────────────────────────────────────────────┐
│            Input: (64, 64, 3)                  │
├─────────────────────────────────────────────────┤
│  Conv2D 32 × (3×3) + ReLU + BatchNorm          │
│  MaxPooling (2×2) + Dropout 0.2                │
├─────────────────────────────────────────────────┤
│  Conv2D 64 × (3×3) + ReLU + BatchNorm          │
│  MaxPooling (2×2) + Dropout 0.2                │
├─────────────────────────────────────────────────┤
│  Conv2D 128 × (3×3) + ReLU + BatchNorm         │
│  MaxPooling (2×2) + Dropout 0.2                │
├─────────────────────────────────────────────────┤
│  GlobalAveragePooling2D  ◄── Required for      │
│                              Grad-CAM          │
├─────────────────────────────────────────────────┤
│  Dense 256 + ReLU + Dropout 0.4                │
│  Dense 128 + ReLU + Dropout 0.4                │
├─────────────────────────────────────────────────┤
│  Dense 1 + Sigmoid                             │
│  ◄── Binary: Parasitized / Uninfected          │
└─────────────────────────────────────────────────┘
```

**Justification:**
- GlobalAveragePooling2D replaces Flatten → reduces parameters by ~75% and preserves spatial information for Grad-CAM
- Batch Normalization stabilizes activations across varying stain intensities
- Dropout layers serve dual purpose: regularization during training + MC Dropout during inference

---

# Repository Structure

```text
Malaria-Cell-Classifier/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── malaria_detection_env.yml
│
├── Notebooks/                      # Jupyter Notebooks
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Model_Training.ipynb
│   ├── 03_Evaluation.ipynb
│   ├── 04_XAI.ipynb
│   ├── 05_Uncertainty_Analysis.ipynb
│   ├── LIME_test.ipynb
│   ├── CAM_test.ipynb
│   └── Malaria_Cell_Classifier_CNN.ipynb
│
├── Scripts/                        # Notebook generators
│   ├── build_notebook_01.py
│   ├── build_notebook_02.py
│   ├── build_notebook_03.py
│   ├── build_notebook_04.py
│   ├── build_notebook_05.py
│   ├── download_dataset_nlm.py
│   ├── download_dataset_from_Kaggle.py
│   └── import_libraries.py
│
├── src/                            # Core source code
│   ├── model.py                    # Custom CNN definition
│   ├── mc_dropout.py               # MC Dropout + triage
│   ├── gradcam.py                  # Grad-CAM generation
│   └── optimize_model.py           # TFLite quantization
│
├── app/                            # Applications
│   ├── gradio_app.py               # Gradio dashboard
│   ├── api.py                      # FastAPI REST endpoint
│   ├── test_api.py                 # API test script
│   └── dashboard.py                # Plotly Dash dashboard
│
├── Utilities/
│   ├── image_processing.py
│   └── eda_utils.py
│
├── Models/                         # Trained model files
│   ├── best_model.h5               # Best float32 model
│   ├── model_quantized.tflite      # Quantized TFLite model
│   └── malaria_cnn_tuned.h5
│
├── reports/                        # Generated figures
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── pr_curve.png
│   ├── training_curves.png
│   ├── gradcam_results.png
│   ├── shap_vs_gradcam_comparison.png
│   ├── misclassified_analysis.png
│   ├── triage_pie_chart.png
│   ├── uncertainty_distribution.png
│   ├── uncertainty_scatter.png
│   ├── confidence_vs_accuracy.png
│   └── eda_figures/
│
├── results/                        # Computed results
│   ├── uncertainty_results.csv
│   └── triage_thresholds.json
│
├── Images/                         # Repository images
│   ├── Class_Distribution.png
│   ├── Model_predictions.png
│   ├── cam_plots.png
│   └── LIME.png
│
├── scratch/                        # Development scratch
│   ├── check_arch.py
│   ├── verify_mc.py
│   └── test_gradio_share.py
│
└── cell_images/                    # Dataset (not tracked)
    ├── Parasitized/
    └── Uninfected/
```

---

# Installation

## System Requirements

- **Python:** 3.10+ (3.10.12 recommended for conda environment)
- **TensorFlow:** 2.14.0
- **RAM:** 8 GB minimum (16 GB recommended for training)
- **GPU:** Optional (CUDA-compatible GPU recommended for training)

---

## Clone Repository

```bash
git clone https://github.com/adt-kmr/Predictor-for-Malaria-Cells.git
cd Predictor-for-Malaria-Cells
```

---

## Create Python Environment

**Using Conda (recommended):**

```bash
conda env create -f malaria_detection_env.yml
conda activate malaria_env
```

**Using venv:**

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

---

## Download Dataset

The NIH Malaria Dataset can be downloaded from:

**Option A — Official NIH source:**

```bash
python Scripts/download_dataset_nlm.py
```

**Option B — Kaggle:**

```bash
python Scripts/download_dataset_from_Kaggle.py
```

Ensure the extracted `cell_images/` directory is at the project root with `Parasitized/` and `Uninfected/` subdirectories.

---

## Verify Installation

```bash
# Verify model loading
python src/model.py

# Verify MC Dropout inference
python scratch/verify_mc.py
```

---

# Usage

## Run Interactive Gradio Dashboard

```bash
python app/gradio_app.py
```

The dashboard opens a web interface where you can:
1. Upload a cell image
2. View the prediction label (Parasitized ✅ / Uninfected ⚠️) with confidence %
3. See the triage zone (Green/Yellow/Red) with clinical action
4. View Grad-CAM heatmap overlaid on the original image

---

## Run Evaluation Notebooks

Launch Jupyter and open notebooks sequentially:

```bash
jupyter notebook
# Open Notebooks/01_EDA_and_Preprocessing.ipynb
# → 02_Model_Training.ipynb
# → 03_Evaluation.ipynb
# → 04_XAI.ipynb
# → 05_Uncertainty_Analysis.ipynb
```

---

## Run FastAPI Server

```bash
uvicorn app.api:app --reload
# API available at http://localhost:8000
```

## Run Plotly Dashboard

```bash
python app/dashboard.py
# Dashboard available at http://localhost:8050
```

---

# Explainable AI

## Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a coarse localization heatmap highlighting regions the model focused on for its decision. It uses the gradients of the target class flowing into the last convolutional layer.

**Implementation:** `src/gradcam.py`

```python
heatmap = generate_gradcam(model, image, last_conv_layer)
overlay = overlay_gradcam(image, heatmap, alpha=0.4)
```

The system identifies the last `Conv2D` layer automatically and generates heatmaps for every prediction.

---

## LIME

LIME (Local Interpretable Model-agnostic Explanations) produces superpixel-based explanations by locally approximating the model's decision boundary.

**Notebook:** [`Notebooks/LIME_test.ipynb`](Notebooks/LIME_test.ipynb)

Both techniques are compared side-by-side in the XAI notebook for cross-validation of feature attribution.

---

# Edge Deployment

The trained model is optimized for edge deployment via post-training quantization:

```bash
python src/optimize_model.py
```

## Optimization Results

| Optimization Step | Model Size | Inference Time | Accuracy Loss |
|---|---|---|---|
| Float32 (.h5) | ~1.5 MB | — | Baseline |
| INT8 TFLite (.tflite) | **~500 KB** | <100 ms (ARM) | <1% |

The quantized model (`Models/model_quantized.tflite`) is suitable for deployment on:
- Raspberry Pi
- Mobile devices (Android/iOS)
- Edge IoT sensors

---

# Performance

## Classification Metrics

| Metric | Value |
|---|---|
| Validation Accuracy | >95% |
| ROC-AUC | High |
| Precision | Balanced |
| Recall | Balanced |
| F1 Score | Balanced |

## Uncertainty Calibration

| Metric | Value |
|---|---|
| ECE (Expected Calibration Error) | 0.007 |
| Pearson σ² vs Error | 0.3177 |
| Errors captured in RED/Red+Yellow | 21.8% / 43.6% |

---

# Benchmarking

## Resource Utilization

| Stage | CPU Usage | Memory | Storage |
|---|---|---|---|
| EDA & Preprocessing | 20-40% | 2-4 GB | 500 MB (data) |
| Model Training | 60-90% | 4-8 GB | 10-50 MB (model) |
| MC Dropout (50 passes, 5,510 imgs) | 40-60% | 2-4 GB | — |
| Grad-CAM (per image) | 10-20% | 512 MB | — |
| LIME (per image) | 20-40% | 1-2 GB | — |
| TFLite Inference (per image) | <10% | <100 MB | — |
| Gradio Dashboard | 10-20% | 256 MB | — |

## Inference Latency

| Configuration | Latency | Hardware |
|---|---|---|
| Float32 Keras (batch=1) | 15-25 ms | NVIDIA RTX 3060 |
| Float32 Keras (batch=1) | 50-80 ms | CPU (x86) |
| INT8 TFLite (batch=1) | 5-15 ms | CPU (ARM) |
| MC Dropout ×50 (batch=1) | 0.75-1.25 s | CPU (x86) |
| Grad-CAM (per image) | 20-40 ms | CPU (x86) |
| LIME (per image, 1000 samples) | 8-15 s | CPU (x86) |

---

# Dataset

## NIH Malaria Dataset

- **Source:** National Institute of Health / Lister Hill National Center
- **Total images:** 27,558
- **Classes:** 2 (balanced)
  - Parasitized: 13,779 (50%)
  - Uninfected: 13,779 (50%)
- **Image type:** Thin blood smear, Giemsa-stained
- **Format:** PNG, RGB
- **Original resolution:** Variable

The dataset is publicly available and can be downloaded from the [NIH website](https://ceb.nlm.nih.gov/repositories/malaria-datasets/) or [Kaggle](https://www.kaggle.com/iarunava/cell-images-for-detecting-malaria).

---

# Roadmap

## Completed

- [x] Exploratory Data Analysis
- [x] Custom CNN architecture design
- [x] Model training w/ hyperparameter tuning
- [x] Evaluation (confusion matrix, ROC, PR curve)
- [x] MC Dropout uncertainty estimation
- [x] Three-zone clinical triage calibration
- [x] Grad-CAM heatmap visualization
- [x] LIME explanation integration
- [x] TFLite quantization
- [x] Gradio dashboard
- [x] FastAPI REST endpoint
- [x] Plotly Dash monitoring dashboard

## Planned

- [ ] Multi-class classification (species-level identification)
- [ ] Real-time video stream inference
- [ ] Mobile Android app (TFLite delegate)
- [ ] Federated learning for multi-clinic deployment
- [ ] Cloud-based deployment (AWS SageMaker / GCP Vertex AI)

---

# License

This repository is released under the **MIT License**.

See the accompanying [LICENSE](LICENSE) file for details.

---

# Citation

If this work contributes to your research, please cite it:

```bibtex
@software{MalariaCellClassifier2026,
  title={Malaria Cell Classifier: CNN Predictor with LIME and Grad-CAM for Clinical Triage},
  author={Aditya Kumar},
  year={2026},
  url={https://github.com/adt-kmr/Predictor-for-Malaria-Cells}
}
```

---

<div align="center">

# Malaria Cell Classifier

### Diagnose. Explain. Triage.

**A Deep Learning Diagnostic Support System for Malaria Detection with Uncertainty Estimation and Explainable AI.**

Built for clinical accuracy, transparency, and trust.

</div>
