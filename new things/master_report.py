"""
One unified table for every model in the project.

All accuracy metrics are recomputed from stored probabilities on the SAME held-out 5,510
images, with the same code, so nothing is quoted from a different harness. Deployment
numbers are measured, not estimated -- including the distilled student, which had not
been through the size/latency pass.

Threshold is 0.5 everywhere in the main table. Tuned operating points are reported
separately: the old models cannot be tuned honestly (they trained on the data that would
have to serve as the tuning set), so tuning only some models would flatter them.
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splits import build_splits

REPORTS = os.path.join(HERE, "reports")
MODELS_DIR = os.path.join(HERE, "models")
OLD_MODELS = os.path.join(os.path.dirname(HERE), "Models")
TMP = os.path.join(HERE, "_sizecheck")
os.makedirs(TMP, exist_ok=True)

splits = build_splits()
y_test = np.array(splits["test"]["labels"])

# ---- Gather probabilities from every source ----
old = json.load(open(os.path.join(REPORTS.replace("new things" + os.sep + "reports",
                                                  ""), "") or "/dev/null")) if False else None
old_json = json.load(open(os.path.join(REPORTS, "new_models_comparison.json")))
z_new = np.load(os.path.join(REPORTS, "tta_probs.npz"))
z_dist = np.load(os.path.join(REPORTS, "distilled_probs.npz"))

PROBS = {
    "CNN v1 (baseline)": np.array(old_json["cnn_v1"]["raw_preds"]),
    "CNN v1 retrained": np.array(old_json["cnn_v1_retrained"]["raw_preds"]),
    "CNN v2 (no aug)": np.array(old_json["cnn_v2"]["raw_preds"]),
    "DenseNet121 (no aug)": np.array(old_json["densenet121"]["raw_preds"]),
    "CNN v2 + aug": z_new["cnn_v2_aug_test"],
    "CNN v2 distilled": z_dist["test"],
    "DenseNet121 + aug": z_new["densenet_aug_test"],
    "Ensemble (0.25/0.75)": 0.25 * z_new["cnn_v2_aug_test"] + 0.75 * z_new["densenet_aug_test"],
}


def ece(y, p, n_bins=10):
    conf = np.where(p >= 0.5, p, 1.0 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


print("=" * 122)
print("ACCURACY METRICS — all models, same held-out 5,510 images, threshold 0.5")
print("=" * 122)
print(f"{'Model':24s} {'Acc':>8s} {'AUROC':>8s} {'F1':>7s} {'Prec':>7s} {'Recall':>7s} "
      f"{'Sens':>7s} {'Spec':>7s} {'ECE':>7s} {'Missed':>7s} {'FalseAl':>8s} {'Err':>6s}")
print("-" * 122)

metrics = {}
for name, p in PROBS.items():
    pred = (p >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred)
    r = {
        "accuracy": accuracy_score(y_test, pred),
        "auroc": roc_auc_score(y_test, p),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "sensitivity": cm[0][0] / cm[0].sum(),   # Parasitized correctly flagged
        "specificity": cm[1][1] / cm[1].sum(),
        "ece": ece(y_test, p),
        "missed": int(cm[0][1]), "false_alarms": int(cm[1][0]),
        "errors": int(cm[0][1] + cm[1][0]),
        "confusion_matrix": cm.tolist(),
    }
    metrics[name] = r
    print(f"{name:24s} {r['accuracy']*100:>7.2f}% {r['auroc']:>8.4f} {r['f1_macro']:>7.4f} "
          f"{r['precision']:>7.4f} {r['recall']:>7.4f} {r['sensitivity']*100:>6.2f}% "
          f"{r['specificity']*100:>6.2f}% {r['ece']:>7.4f} {r['missed']:>7d} "
          f"{r['false_alarms']:>8d} {r['errors']:>6d}")

# ---- Deployment cost ----
print("\n" + "=" * 122)
print("DEPLOYMENT COST — measured")
print("=" * 122)
print(f"{'Model':24s} {'params':>10s} {'input':>7s} {'weights':>9s} {'int8':>8s} "
      f"{'ms/img':>8s} {'MC-50':>9s} {'act.RAM':>9s}")
print("-" * 122)

SPECS = [
    ("CNN v1 (baseline)", os.path.join(OLD_MODELS, "best_model.h5"), 64),
    ("CNN v2 + aug", os.path.join(MODELS_DIR, "best_cnn_v2_aug.h5"), 64),
    ("CNN v2 distilled", os.path.join(MODELS_DIR, "best_cnn_v2_distilled.h5"), 64),
    ("DenseNet121 + aug", os.path.join(MODELS_DIR, "best_densenet_aug.h5"), 96),
]

cost = {}
for name, path, size in SPECS:
    if not os.path.exists(path):
        print(f"[skip] {name}")
        continue
    m = tf.keras.models.load_model(path, compile=False)
    wp = os.path.join(TMP, f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.h5")
    m.save(wp, include_optimizer=False)
    w_mb = os.path.getsize(wp) / 1e6

    cq = tf.lite.TFLiteConverter.from_keras_model(m)
    cq.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_mb = len(cq.convert()) / 1e6

    # Peak single-image activation memory: largest layer output, float32. A rough but
    # useful proxy for the RAM an interpreter must hold beyond the weights.
    peak = 0
    for layer in m.layers:
        shp = layer.output.shape
        if shp is not None and len(shp) == 4 and all(d is not None for d in shp[1:]):
            peak = max(peak, int(np.prod(shp[1:])))
    act_kb = peak * 4 / 1024

    x = np.random.rand(32, size, size, 3).astype("float32")
    m.predict(x, verbose=0)
    t0 = time.time()
    for _ in range(3):
        m.predict(x, verbose=0)
    ms_img = (time.time() - t0) / (3 * 32) * 1000
    t0 = time.time()
    for _ in range(50):
        m(x, training=True)
    mc50 = (time.time() - t0) / 32 * 1000

    cost[name] = {"params": int(m.count_params()), "input": size, "weights_mb": w_mb,
                  "int8_mb": int8_mb, "ms_per_img": ms_img, "mc50_ms": mc50,
                  "peak_activation_kb": act_kb}
    print(f"{name:24s} {m.count_params():>10,} {size:>6d}p {w_mb:>8.1f}M {int8_mb:>7.2f}M "
          f"{ms_img:>7.1f} {mc50:>8.0f}ms {act_kb:>8.0f}K")
    tf.keras.backend.clear_session()

with open(os.path.join(REPORTS, "master_report.json"), "w") as f:
    json.dump({"accuracy": {k: {kk: (vv if not isinstance(vv, np.generic) else float(vv))
                                for kk, vv in v.items()} for k, v in metrics.items()},
               "cost": cost}, f, indent=2, default=float)
print(f"\n[done] -> {os.path.join(REPORTS, 'master_report.json')}")
