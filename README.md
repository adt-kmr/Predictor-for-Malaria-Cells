# Malaria Cell Classification: CNN-Predictor with LIME & Grad-CAM

This repository hosts a state-of-the-art diagnostic support system for malaria detection using deep learning on thin blood smear images. It features a robust CNN architecture, uncertainty estimation via MC Dropout, and deep interpretability through Explainable AI (XAI).

## 1. Problem Understanding & Dataset Analysis
**Domain:** Malaria remains a leading cause of mortality globally. Manual microscopic examination of blood smears is time-consuming and prone to human error. Automation via Deep Learning can significantly accelerate triage in resource-constrained environments.

**Dataset:** The project utilizes the **NIH Malaria Dataset**, containing **27,558** cell images. 
- **Class Distribution:** The dataset is perfectly balanced with **13,779** samples each for 'Parasitized' and 'Uninfected' classes, ensuring no class bias during training.
- **Insights:** EDA reveals significant variance in cell shapes and staining intensities. Parasitized cells typically exhibit distinct purple chromatin spots or rings (trophozoites), while uninfected cells are largely uniform.

## 2. Model Design & Justification
**Architecture:** A custom deep Convolutional Neural Network (CNN) specifically tuned for medical image features.
- **Feature Extraction:** Three sequential blocks of (Conv2D -> BatchNorm -> MaxPooling -> Dropout). Batch Normalization is used to stabilize learning, while Dropout (20%) prevents overfitting on staining artifacts.
- **Global Average Pooling (GAP):** Instead of a Flatten layer, GAP is employed to reduce total parameter count and make the model more interpretable for Grad-CAM.
- **Final Layers:** Dense layers with ReLU activation followed by a Sigmoid output for binary classification.
- **Justification:** This design balances depth for feature hierarchical learning with a slim footprint suitable for edge deployment.

## 3. Data Preprocessing & Feature Engineering
- **Standardization:** All images are resized to **64x64 pixels** to ensure consistent input dimensions.
- **Normalization:** Pixel intensities are rescaled to the [0, 1] range.
- **Splitting:** A strict 80/20 train-validation split is implemented using `ImageDataGenerator`.
- **Augmentation:** To improve generalization, the training pipeline includes random rotations, shifts, and horizontal flips, simulating variances in microscopic slide placement.

## 4. Model Training & Evaluation
- **Hyperparameter Tuning:** The model was trained using an Adam optimizer with an initial learning rate of 0.001. A `ReduceLROnPlateau` callback was implemented to decay the learning rate when validation loss stagnated.
- **Performance Metrics:** 
  - **Accuracy:** Reached >95% on validation data.
  - **ROC-AUC:** High Area Under the Curve indicates excellent discriminative power.
  - **Uncertainty:** Integrated Monte Carlo (MC) Dropout to calculate prediction variance, flagging "uncertain" cases for human review.

## 5. Interpretability & Visualization
Visualizing the internal logic of the model is critical for clinical trust:
- **Confusion Matrix:** Evaluated to minimize False Negatives (critical in malaria diagnosis).
- **Training Curves:** Detailed plots for loss/accuracy over epochs were generated to verify convergence.
- **Uncertainty Distribution:** Histograms showing the model's confidence levels across the test set.

## 6. Deployment Readiness / Application Insight
- **Scalability:** The model is converted to **TFLite** format for deployment on mobile devices and edge IoT sensors.
- **API Design:** A **FastAPI** wrapper is provided, enabling remote inference via REST calls.
- **Ethical Considerations:** The system is designed as a **Decision Support System**. It outputs a "Triage" status (Green/Yellow/Red) based on both prediction and uncertainty, ensuring high-risk or ambiguous cases are escalated to a human pathologist.

## 7. Bonus: Explainable AI (XAI)
To build clinician trust, the project implements:
- **Grad-CAM:** Generates heatmaps indicating the specific region of the cell (e.g., the parasite ring) that led to a positive classification.
- **SHAP Comparison:** Provides a global and local feature importance analysis, comparing additive feature attributions with gradient-based localizations.

## 8. Bonus: Integration with Real Sensors / APIs
- **Hardware Loop:** The design envisions a digital camera-mounted microscope feeding images directly into the `src/gradcam.py` pipeline.
- **REST API:** A fully functional FastAPI implementation (`app/test_api.py`) demonstrates how the model can be integrated into a broader clinical LIMS (Laboratory Information Management System).

## 9. Bonus: Model Optimization
- **Post-Training Quantization:** The model is optimized using **8-bit Integer Quantization**, reducing the model size from ~1.5MB (.h5) to <500KB (.tflite) with negligible loss in accuracy.
- **Efficiency:** This enables sub-100ms inference on low-power ARM processors (e.g., Raspberry Pi or mobile phones).

## 10. Bonus: Creative Visualization / Dashboard
An interactive **Gradio Dashboard** is included in the `app/` directory. It allows users to:
1. Upload a cell image.
2. View the classification result and Triage color code.
3. Observe the **Grad-CAM heatmap** overlaid on the original image.
4. View the **Uncertainty Score**, providing a measure of how much the clinician should trust the specific prediction.

---

## Instructions: How to Run Locally

Follow these steps to set up the repository and run the classification tool on your local device.

### 1. Prerequisites
Ensure you have Python 3.9+ and `conda` (recommended) or `pip` installed.

### 2. Environment Setup
Clone the repository and install the dependencies:
```bash
# Clone the repo
git clone https://github.com/your-username/CNN-Predictor-Malaria.git
cd CNN-Predictor-Malaria

# Create environment
conda env create -f malaria_detection_env.yml
conda activate malaria_env

# OR using pip
pip install -r requirements.txt
