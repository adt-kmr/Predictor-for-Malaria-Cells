"""
Build the best final predictor from the augmented models, then score it ONCE on the
held-out test set.

Three cheap accuracy sources are stacked on top of the trained networks:

  1. Test-time augmentation. Cell orientation is arbitrary, so a prediction should not
     depend on it. Each image is scored under 4 dihedral transforms (identity, hflip,
     vflip, both) and the probabilities averaged. Costs 4x inference, no retraining.

  2. Ensembling. CNN v2 and DenseNet121 make different mistakes -- in the un-augmented
     runs CNN v2 produced fewer false alarms (86 vs 93) while DenseNet missed fewer
     infections (140 vs 154). A weighted probability average exploits that disagreement.

  3. Threshold tuning. Both models score ROC-AUC ~0.99 while sitting at ~95.7% accuracy
     at the default 0.5 cutoff, which means the cutoff -- not the ranking -- is the
     binding constraint.

All three are fit on inner_val ONLY. The test set is loaded once, at the end, and never
influences a single choice. That is the difference from every earlier experiment in this
repo, where the reported split also drove early stopping.
"""
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splits import build_splits, as_dataframe, CLASS_NAMES

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
BATCH = 64

# Dihedral transforms. Flips commute with per-pixel scaling, so applying them inside
# preprocessing_function (which runs before `rescale`) is equivalent to applying them
# to the final tensor.
TTA = {
    "identity": lambda a: a,
    "hflip": lambda a: a[:, ::-1],
    "vflip": lambda a: a[::-1],
    "hvflip": lambda a: a[::-1, ::-1],
}

MODELS = [
    ("cnn_v2_aug", os.path.join(MODELS_DIR, "best_cnn_v2_aug.h5"), 64, "rescale"),
    ("densenet_aug", os.path.join(MODELS_DIR, "best_densenet_aug.h5"), 96, "densenet"),
]


def predict_tta(model, df, img_size, prep):
    """Mean probability over the 4 dihedral transforms."""
    out = []
    for name, fn in TTA.items():
        if prep == "densenet":
            kw = {"preprocessing_function": lambda a, f=fn: densenet_preprocess(f(a))}
        else:
            kw = {"preprocessing_function": fn, "rescale": 1.0 / 255}
        gen = ImageDataGenerator(**kw).flow_from_dataframe(
            df, directory=None, x_col="filename", y_col="class", classes=CLASS_NAMES,
            class_mode="binary", target_size=(img_size, img_size), batch_size=BATCH,
            shuffle=False, validate_filenames=False)
        out.append(model.predict(gen, verbose=0).flatten())
    per_view = np.stack(out)          # (4, N)
    return per_view[0], per_view.mean(axis=0)   # plain, tta


def metrics(y, probs, thr):
    pred = (probs >= thr).astype(int)
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, probs)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "missed_infections": int(confusion_matrix(y, pred)[0][1]),
        "false_alarms": int(confusion_matrix(y, pred)[1][0]),
    }


def best_threshold(y, probs):
    grid = np.arange(0.05, 0.96, 0.01)
    accs = [accuracy_score(y, (probs >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(accs))])


splits = build_splits()
df_val, y_val = as_dataframe(splits["inner_val"]), np.array(splits["inner_val"]["labels"])
df_test, y_test = as_dataframe(splits["test"]), np.array(splits["test"]["labels"])
print(f"[info] inner_val {len(y_val)} | test {len(y_test)}", flush=True)

val_p, test_p = {}, {}
for key, path, size, prep in MODELS:
    if not os.path.exists(path):
        print(f"[skip] {key}: {path} missing", flush=True)
        continue
    print(f"\n[info] scoring {key} ({size}px, {prep}) with 4-view TTA", flush=True)
    m = tf.keras.models.load_model(path, compile=False)
    v_plain, v_tta = predict_tta(m, df_val, size, prep)
    t_plain, t_tta = predict_tta(m, df_test, size, prep)
    val_p[key] = {"plain": v_plain, "tta": v_tta}
    test_p[key] = {"plain": t_plain, "tta": t_tta}
    print(f"       inner_val acc @0.5  plain={accuracy_score(y_val,(v_plain>=.5).astype(int)):.4f}"
          f"  tta={accuracy_score(y_val,(v_tta>=.5).astype(int)):.4f}", flush=True)
    tf.keras.backend.clear_session()

keys = list(val_p)
assert keys, "no augmented models found -- train them first"

# ---- Fit ensemble weight + threshold on inner_val only ----
if len(keys) == 2:
    a, b = keys
    grid_w = np.arange(0.0, 1.001, 0.05)
    best = (-1.0, 0.5, 0.5)
    for w in grid_w:
        p = w * val_p[a]["tta"] + (1 - w) * val_p[b]["tta"]
        thr = best_threshold(y_val, p)
        acc = accuracy_score(y_val, (p >= thr).astype(int))
        if acc > best[0]:
            best = (acc, float(w), thr)
    val_acc, W, THR = best
    print(f"\n[fit] ensemble weight {W:.2f}*{a} + {1-W:.2f}*{b}", flush=True)
    print(f"[fit] threshold {THR:.2f}  (inner_val acc {val_acc:.4f})", flush=True)
    ens_test = W * test_p[a]["tta"] + (1 - W) * test_p[b]["tta"]
else:
    a = keys[0]
    W, THR = 1.0, best_threshold(y_val, val_p[a]["tta"])
    ens_test = test_p[a]["tta"]
    print(f"\n[fit] single model {a}, threshold {THR:.2f}", flush=True)

# ---- Score everything ONCE on the held-out test set ----
results = {"ensemble_weight": W, "threshold": THR, "members": keys, "test_n": int(len(y_test))}
rows = []
for key in keys:
    results[f"{key}_plain"] = metrics(y_test, test_p[key]["plain"], 0.5)
    results[f"{key}_tta"] = metrics(y_test, test_p[key]["tta"], 0.5)
    results[f"{key}_tta_thr"] = metrics(y_test, test_p[key]["tta"], THR)
    rows.append((f"{key} (plain, thr 0.5)", results[f"{key}_plain"]))
    rows.append((f"{key} + TTA (thr 0.5)", results[f"{key}_tta"]))
    rows.append((f"{key} + TTA + tuned thr", results[f"{key}_tta_thr"]))

results["ensemble_tta_thr"] = metrics(y_test, ens_test, THR)
results["ensemble_tta_half"] = metrics(y_test, ens_test, 0.5)
rows.append(("ENSEMBLE + TTA (thr 0.5)", results["ensemble_tta_half"]))
rows.append(("ENSEMBLE + TTA + tuned thr", results["ensemble_tta_thr"]))

print("\n" + "=" * 96)
print("HELD-OUT TEST SET (5,510 images, never used for training, early stopping or tuning)")
print("=" * 96)
print(f"{'Configuration':34s} {'Accuracy':>9s} {'ROC-AUC':>9s} {'F1':>8s} "
      f"{'Missed':>8s} {'FalseAl':>8s}")
print("-" * 96)
for label, r in rows:
    print(f"{label:34s} {r['accuracy']*100:>8.2f}% {r['roc_auc']:>9.4f} {r['f1_macro']:>8.4f} "
          f"{r['missed_infections']:>8d} {r['false_alarms']:>8d}")

np.save(os.path.join(REPORTS_DIR, "best_ensemble_test_probs.npy"), ens_test)
with open(os.path.join(REPORTS_DIR, "best_model_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\n[done] -> {os.path.join(REPORTS_DIR, 'best_model_results.json')}", flush=True)
