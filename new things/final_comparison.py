"""
Complete side-by-side: accuracy AND deployment cost for every model, plus the
sensitivity-targeted operating point for each candidate individually.

build_best_model.py only tuned a clinical threshold for the ensemble, so CNN v2 and
DenseNet121 were being judged at an accuracy-optimal cutoff that suits neither. This
re-picks a 98%-sensitivity threshold per model from the cached TTA probabilities (no
re-inference needed) so the tiny-version decision compares like with like.

Deployment numbers are measured on the augmented weights. Architecture is unchanged from
the un-augmented runs, so sizes should match -- measured rather than assumed.
"""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
MODELS_DIR = os.path.join(HERE, "models")
TMP = os.path.join(HERE, "_sizecheck")
os.makedirs(TMP, exist_ok=True)

import sys
sys.path.insert(0, HERE)
from splits import build_splits

splits = build_splits()
y_val = np.array(splits["inner_val"]["labels"])
y_test = np.array(splits["test"]["labels"])

z = np.load(os.path.join(REPORTS, "tta_probs.npz"))
W = 0.25
P = {
    "cnn_v2_aug": (z["cnn_v2_aug_val"], z["cnn_v2_aug_test"]),
    "densenet_aug": (z["densenet_aug_val"], z["densenet_aug_test"]),
    "ensemble": (W * z["cnn_v2_aug_val"] + (1 - W) * z["densenet_aug_val"],
                 W * z["cnn_v2_aug_test"] + (1 - W) * z["densenet_aug_test"]),
}


def thr_for_sensitivity(y, p, target=0.98):
    pos = np.sort(p[y == 0])
    idx = min(int(np.floor(target * len(pos))), len(pos) - 1)
    return float(np.nextafter(pos[idx], 1.0))


def score(y, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred)
    return {
        "threshold": round(float(thr), 4),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "sensitivity": float(cm[0][0] / cm[0].sum()),
        "specificity": float(cm[1][1] / cm[1].sum()),
        "missed_infections": int(cm[0][1]),
        "false_alarms": int(cm[1][0]),
        "total_errors": int(cm[0][1] + cm[1][0]),
    }


print("=" * 104)
print("ACCURACY — held-out test (5,510), each model at ITS OWN 98%-sensitivity threshold")
print("=" * 104)
print(f"{'Model':22s} {'thr':>6s} {'Acc':>8s} {'AUC':>8s} {'F1':>7s} {'Sens':>7s} "
      f"{'Spec':>7s} {'Missed':>7s} {'FalseAl':>8s} {'Errors':>7s}")
print("-" * 104)

acc_rows = {}
for key, (pv, pt) in P.items():
    thr = thr_for_sensitivity(y_val, pv, 0.98)
    r = score(y_test, pt, thr)
    acc_rows[key] = r
    print(f"{key:22s} {r['threshold']:>6.3f} {r['accuracy']*100:>7.2f}% {r['roc_auc']:>8.4f} "
          f"{r['f1_macro']:>7.4f} {r['sensitivity']*100:>6.2f}% {r['specificity']*100:>6.2f}% "
          f"{r['missed_infections']:>7d} {r['false_alarms']:>8d} {r['total_errors']:>7d}")

# ---- Deployment cost of the augmented weights ----
print("\n" + "=" * 104)
print("DEPLOYMENT COST (measured on the augmented weights)")
print("=" * 104)
print(f"{'Model':22s} {'params':>10s} {'weights':>9s} {'TFLite':>9s} {'int8':>8s} "
      f"{'ms/img':>8s} {'MC-50':>9s}")
print("-" * 104)

SPECS = [("cnn_v2_aug", os.path.join(MODELS_DIR, "best_cnn_v2_aug.h5"), 64),
         ("densenet_aug", os.path.join(MODELS_DIR, "best_densenet_aug.h5"), 96)]
cost_rows = {}
for label, path, size in SPECS:
    m = tf.keras.models.load_model(path, compile=False)
    params = m.count_params()
    wp = os.path.join(TMP, f"{label}_w.h5")
    m.save(wp, include_optimizer=False)
    w_mb = os.path.getsize(wp) / 1e6

    tfl = tf.lite.TFLiteConverter.from_keras_model(m).convert()
    cq = tf.lite.TFLiteConverter.from_keras_model(m)
    cq.optimizations = [tf.lite.Optimize.DEFAULT]
    q = cq.convert()

    x = np.random.rand(32, size, size, 3).astype("float32")
    m.predict(x, verbose=0)
    t0 = time.time()
    for _ in range(3):
        m.predict(x, verbose=0)
    per_img = (time.time() - t0) / (3 * 32) * 1000
    t0 = time.time()
    for _ in range(50):
        m(x, training=True)
    mc = (time.time() - t0) / 32 * 1000

    cost_rows[label] = {"params": int(params), "weights_mb": w_mb,
                        "tflite_mb": len(tfl) / 1e6, "int8_mb": len(q) / 1e6,
                        "ms_per_img": per_img, "mc50_ms": mc}
    print(f"{label:22s} {params:>10,} {w_mb:>8.1f}M {len(tfl)/1e6:>8.1f}M {len(q)/1e6:>7.1f}M "
          f"{per_img:>7.1f} {mc:>8.0f}ms")
    tf.keras.backend.clear_session()

c1, c2 = cost_rows["cnn_v2_aug"], cost_rows["densenet_aug"]
print(f"{'ensemble (both)':22s} {c1['params']+c2['params']:>10,} "
      f"{c1['weights_mb']+c2['weights_mb']:>8.1f}M {c1['tflite_mb']+c2['tflite_mb']:>8.1f}M "
      f"{c1['int8_mb']+c2['int8_mb']:>7.1f}M {c1['ms_per_img']+c2['ms_per_img']:>7.1f} "
      f"{c1['mc50_ms']+c2['mc50_ms']:>8.0f}ms")

with open(os.path.join(REPORTS, "final_comparison.json"), "w") as f:
    json.dump({"accuracy": acc_rows, "cost": cost_rows}, f, indent=2)
print(f"\n[done] -> {os.path.join(REPORTS, 'final_comparison.json')}")
