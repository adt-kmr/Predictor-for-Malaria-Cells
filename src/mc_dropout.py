"""
Legacy MC Dropout helpers, kept for the notebooks that import them.

**New code should use `final/serve.py` instead.** These functions are correct as far as
they go -- BatchNorm is pinned to inference mode here, so sigma^2 does measure Dropout
sampling -- but they carry no knowledge of which model they are being applied to, and that
is where the serving code went wrong:

  * `get_triage_zone` defaults to tau_low=0.015, tau_high=0.040. Those match no model in
    this project. The calibrated values are tau_low=5.1e-3 / tau_high=2.3e-2 for CNN v1,
    2.4e-3 / 6.9e-3 for CNN v2 and 3.6e-4 / 3.4e-3 for DenseNet121 -- more than an order of
    magnitude apart, so a shared default is meaningless whichever number it holds.
  * `classify_prediction` hardcodes a 0.5 cutoff. DenseNet121's own operating point is
    0.771; at 0.5 it misses 199 infections on the held-out test set against 118 at 0.771.
  * `n_passes` is a free parameter, but sigma^2 from 20 passes is a noisier estimate on a
    different scale than sigma^2 from 50, and the thresholds were fitted at 50.

`final/serve.py` reads all three of those -- weights, decision threshold, triage cuts --
out of the pipeline's own result files, keyed by the model being served, so there is
nothing to keep in sync by hand.
"""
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
