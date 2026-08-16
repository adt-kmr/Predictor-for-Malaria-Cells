"""
Evaluate the distilled student on the held-out test set, at operating points matched to
every other model, and answer the question distillation was actually run to answer:

  Does the student's softened probability distribution let it reach high sensitivity
  without the false-alarm blowup that plain CNN v2 + aug suffers?

Plain CNN v2 + aug needs threshold 0.940 to hit 98% sensitivity and produces 305 false
alarms there (92.78% accuracy). DenseNet121 + aug needs 0.772 and produces 72. If the
student lands nearer DenseNet's behaviour while staying at 1.35M params / 1.4 MB int8,
it is the better tiny model regardless of its worse hard cross-entropy.

Thresholds are chosen on inner_val; the test set is scored once.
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

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splits import build_splits, as_dataframe, CLASS_NAMES

REPORTS = os.path.join(HERE, "reports")
STUDENT = os.path.join(HERE, "models", "best_cnn_v2_distilled.h5")
TTA = {"identity": lambda a: a, "hflip": lambda a: a[:, ::-1],
       "vflip": lambda a: a[::-1], "hvflip": lambda a: a[::-1, ::-1]}

splits = build_splits()
df_val, y_val = as_dataframe(splits["inner_val"]), np.array(splits["inner_val"]["labels"])
df_test, y_test = as_dataframe(splits["test"]), np.array(splits["test"]["labels"])


def tta_probs(model, df):
    views = []
    for fn in TTA.values():
        gen = ImageDataGenerator(preprocessing_function=fn, rescale=1.0 / 255
                                 ).flow_from_dataframe(
            df, directory=None, x_col="filename", y_col="class", classes=CLASS_NAMES,
            class_mode="binary", target_size=(64, 64), batch_size=64,
            shuffle=False, validate_filenames=False)
        views.append(model.predict(gen, verbose=0).flatten())
    return np.stack(views).mean(axis=0)


# The student was compiled with a custom loss/metrics; compile=False sidesteps needing
# those objects at load time since we only ever call predict().
m = tf.keras.models.load_model(STUDENT, compile=False)
pv, pt = tta_probs(m, df_val), tta_probs(m, df_test)
np.savez(os.path.join(REPORTS, "distilled_probs.npz"), val=pv, test=pt)


def score(y, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred)
    return {"threshold": round(float(thr), 4),
            "accuracy": float(accuracy_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, p)),
            "f1_macro": float(f1_score(y, pred, average="macro")),
            "sensitivity": float(cm[0][0] / cm[0].sum()),
            "specificity": float(cm[1][1] / cm[1].sum()),
            "missed_infections": int(cm[0][1]), "false_alarms": int(cm[1][0]),
            "total_errors": int(cm[0][1] + cm[1][0])}


def best_acc_threshold(y, p):
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[int(np.argmax([accuracy_score(y, (p >= t).astype(int)) for t in grid]))])


def thr_for_sensitivity(y, p, target):
    pos = np.sort(p[y == 0])
    return float(np.nextafter(pos[min(int(np.floor(target * len(pos))), len(pos) - 1)], 1.0))


rows = {}
rows["accuracy-optimal"] = score(y_test, pt, best_acc_threshold(y_val, pv))
for t in (0.97, 0.98, 0.99):
    rows[f"sensitivity {t:.0%}"] = score(y_test, pt, thr_for_sensitivity(y_val, pv, t))

print("\n" + "=" * 100)
print("DISTILLED CNN v2 — held-out test (5,510), 4-view TTA")
print("=" * 100)
print(f"{'Operating point':22s} {'thr':>6s} {'Acc':>8s} {'AUC':>8s} {'Sens':>7s} {'Spec':>7s} "
      f"{'Missed':>7s} {'FalseAl':>8s} {'Errors':>7s}")
print("-" * 100)
for label, r in rows.items():
    print(f"{label:22s} {r['threshold']:>6.3f} {r['accuracy']*100:>7.2f}% {r['roc_auc']:>8.4f} "
          f"{r['sensitivity']*100:>6.2f}% {r['specificity']*100:>6.2f}% "
          f"{r['missed_infections']:>7d} {r['false_alarms']:>8d} {r['total_errors']:>7d}")

# Calibration spread: the mechanism distillation was supposed to fix. A model piling
# its outputs onto 0 and 1 has nothing left to trade when the threshold moves.
z = np.load(os.path.join(REPORTS, "tta_probs.npz"))
print(f"\n{'Model':22s} {'<0.1 or >0.9':>14s} {'0.2-0.8':>10s}   (test probability spread)")
print("-" * 60)
for name, p in [("cnn_v2_aug", z["cnn_v2_aug_test"]), ("densenet_aug", z["densenet_aug_test"]),
                ("cnn_v2_distilled", pt)]:
    print(f"{name:22s} {float(((p < .1) | (p > .9)).mean())*100:>13.1f}% "
          f"{float(((p >= .2) & (p <= .8)).mean())*100:>9.1f}%")

with open(os.path.join(REPORTS, "distilled_test_results.json"), "w") as f:
    json.dump(rows, f, indent=2)
print(f"\n[done] -> {os.path.join(REPORTS, 'distilled_test_results.json')}")
