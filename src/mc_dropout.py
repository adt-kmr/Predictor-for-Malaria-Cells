import numpy as np
import tensorflow as tf

def mc_dropout_predict(model, images, n_passes=50):
    """
    Run N stochastic forward passes with dropout active to estimate epistemic uncertainty.
    """
    all_preds = []
    # Convert to tensor if numpy
    if not isinstance(images, tf.Tensor):
        images = tf.convert_to_tensor(images, dtype=tf.float32)
        
    # Freeze BN layers to prevent bias when batch size is 1
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    for _ in range(n_passes):
        # training=True keeps Dropout behavior active during inference
        preds = model(images, training=True)
        all_preds.append(preds.numpy())
        
    all_preds = np.array(all_preds)  # shape: (n_passes, n_samples, 1)
    mean_preds = all_preds.mean(axis=0)
    uncertainty = all_preds.var(axis=0)  # epistemic uncertainty
    return mean_preds, uncertainty

def get_triage_zone(uncertainty, tau_low=0.015, tau_high=0.040):
    """
    Returns the triage zone and clinical action based on uncertainty variance.
    """
    if uncertainty < tau_low:
        return "GREEN", "High confidence — auto-report", "LOW"
    elif uncertainty < tau_high:
        return "YELLOW", "Borderline — second opinion recommended", "MEDIUM"
    else:
        return "RED", "High uncertainty — mandatory expert review", "HIGH"

def classify_prediction(mean_pred):
    """
    Returns formatted prediction class and confidence %.
    Note: Label 0 is Parasitized, 1 is Uninfected.
    """
    val = float(mean_pred[0])
    if val < 0.5:
        # Parasitized
        conf = (1.0 - val) * 100.0
        return "PARASITIZED ⚠️", conf
    else:
        conf = val * 100.0
        return "UNINFECTED ✅", conf
