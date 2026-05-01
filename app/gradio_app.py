import gradio as gr
import tensorflow as tf
import numpy as np
import cv2
import sys
import os

# Ensure src modules can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.mc_dropout import mc_dropout_predict, get_triage_zone, classify_prediction
from src.gradcam import generate_gradcam, overlay_gradcam
import json

# Try loading the model globally
MODEL_PATH = "Models/best_model.h5"
THRESHOLDS_PATH = "results/triage_thresholds.json"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    # Detect last conv layer
    last_conv_layer = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)][-1].name
except Exception as e:
    model = None
    last_conv_layer = None
    print(f"Warning: Could not load model from {MODEL_PATH}. Error: {e}")

def process_image(image):
    if model is None:
        return "Error: Model not found", "0%", "N/A", "N/A", image

    # Preprocess
    img_resized = cv2.resize(image, (64, 64))
    img_array = img_resized / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # MC Dropout inference
    mean_pred, uncertainty = mc_dropout_predict(model, img_batch, n_passes=50)
    
    # Classification
    pred_label, conf = classify_prediction(mean_pred[0])
    
    # Load thresholds if exist, else use defaults
    tau_low, tau_high = 0.015, 0.040
    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH, 'r') as f:
            th = json.load(f)
            tau_low = th.get('tau_low', tau_low)
            tau_high = th.get('tau_high', tau_high)

    zone, action, uncert_lvl = get_triage_zone(float(np.squeeze(uncertainty)), tau_low, tau_high)
    
    # Generate Grad-CAM (using deterministic inference for XAI to match Mean prediction)
    heatmap = generate_gradcam(model, img_batch, last_conv_layer)
    gradcam_img = overlay_gradcam(img_array, heatmap, alpha=0.4)
    
    # Return mapping
    conf_str = f"{conf:.2f}%"
    triage_status = f"{action}"
    uncert_str = f"{uncert_lvl} (Var: {float(np.squeeze(uncertainty)):.4f})"

    return pred_label, conf_str, uncert_str, triage_status, gradcam_img

# Gradio Interface
description_text = """
# Malaria Diagnostic Support System (MC Dropout & Grad-CAM)
Upload a peripheral blood smear cell image. The system will use **Monte Carlo Dropout** to measure epistemic uncertainty.

### Triage Zones:
- 🟩 **GREEN**: High confidence (Auto-report)
- 🟨 **YELLOW**: Borderline (Second opinion recommended)
- 🟥 **RED**: High uncertainty (Mandatory expert human review)
"""

iface = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="numpy", label="Upload Cell Image"),
    outputs=[
        gr.Textbox(label="Prediction Label"),
        gr.Textbox(label="Confidence"),
        gr.Textbox(label="Uncertainty Level"),
        gr.Textbox(label="Triage Status"),
        gr.Image(type="numpy", label="Grad-CAM Visualization")
    ],
    title="Malaria Diagnostic AI",
    description=description_text
)

if __name__ == "__main__":
    iface.launch(share=True, debug=True)
