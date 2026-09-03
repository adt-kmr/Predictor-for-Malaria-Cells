"""
Measure what each trained model ACTUALLY costs to deploy.

The .h5 files on disk are misleading: Keras saves Adam's optimizer state (two moment
tensors per weight) alongside the weights, roughly tripling the file. What ships is the
weights, and what ships to an edge device is a quantized TFLite file. This measures all
three, plus the inference latency that matters most for this project -- the 50-pass
MC-Dropout loop, which multiplies every per-image cost by 50.
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TMP = os.path.join(HERE, "_sizecheck")
os.makedirs(TMP, exist_ok=True)

SPECS = [
    ("Custom CNN v1", os.path.join(ROOT, "Models", "best_model.h5"), 64),
    ("Custom CNN v2", os.path.join(HERE, "models", "custom_cnn_v2_model.h5"), 64),
    ("DenseNet121", os.path.join(HERE, "models", "densenet121_model.h5"), 96),
]

MC_PASSES = 50
BATCH = 32

print(f"{'Model':16s} {'params':>10s} {'.h5':>9s} {'weights':>9s} {'TFLite':>9s} "
      f"{'int8':>8s} {'ms/img':>8s} {'MC-50':>9s}")
print("-" * 88)

for label, path, size in SPECS:
    m = tf.keras.models.load_model(path, compile=False)
    params = m.count_params()
    h5_mb = os.path.getsize(path) / 1e6

    # Weights only: re-save without optimizer state.
    w_path = os.path.join(TMP, f"{label.replace(' ', '_')}_weights.h5")
    m.save(w_path, include_optimizer=False)
    w_mb = os.path.getsize(w_path) / 1e6

    # TFLite float32 and int8-quantized.
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    tfl = conv.convert()
    tfl_mb = len(tfl) / 1e6

    conv_q = tf.lite.TFLiteConverter.from_keras_model(m)
    conv_q.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl_q = conv_q.convert()
    q_mb = len(tfl_q) / 1e6

    # Latency: single deterministic pass, and the 50-pass MC-Dropout loop.
    x = np.random.rand(BATCH, size, size, 3).astype("float32")
    m.predict(x, verbose=0)  # warm up
    t0 = time.time()
    for _ in range(3):
        m.predict(x, verbose=0)
    per_img_ms = (time.time() - t0) / (3 * BATCH) * 1000

    t0 = time.time()
    for _ in range(MC_PASSES):
        m(x, training=True)
    mc_ms = (time.time() - t0) / BATCH * 1000

    print(f"{label:16s} {params:>10,} {h5_mb:>8.1f}M {w_mb:>8.1f}M {tfl_mb:>8.1f}M "
          f"{q_mb:>7.1f}M {per_img_ms:>7.1f} {mc_ms:>8.0f}ms")
    tf.keras.backend.clear_session()

print("\nMC-50 = wall-clock ms per image for a full 50-pass MC-Dropout uncertainty estimate.")
