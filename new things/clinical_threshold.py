"""
Pick an operating point for SCREENING, not for headline accuracy.

The accuracy-optimal threshold found by build_best_model.py maximises total correct
predictions, which treats a missed infection and a false alarm as equally costly. In
malaria screening they are not: a missed infection is a patient sent home untreated,
while a false alarm costs a technician a second look under the microscope.

That default produced a real regression. On the held-out test set the augmented
DenseNet121 misses 202 infections against the un-augmented model's 140 -- better
accuracy, worse clinically. This script re-picks the threshold on inner_val to hit a
target sensitivity for Parasitized cells, then reports what that costs on the test set.

Label convention: Parasitized=0, Uninfected=1, and the sigmoid predicts P(Uninfected).
So "predict Uninfected if p >= thr", and RAISING thr catches more infections.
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

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splits import build_splits, as_dataframe, CLASS_NAMES

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
PROBS_NPZ = os.path.join(REPORTS_DIR, "tta_probs.npz")
BATCH = 64

TTA = {"identity": lambda a: a, "hflip": lambda a: a[:, ::-1],
       "vflip": lambda a: a[::-1], "hvflip": lambda a: a[::-1, ::-1]}
MODELS = [("cnn_v2_aug", os.path.join(MODELS_DIR, "best_cnn_v2_aug.h5"), 64, "rescale"),
          ("densenet_aug", os.path.join(MODELS_DIR, "best_densenet_aug.h5"), 96, "densenet")]

splits = build_splits()
df_val, y_val = as_dataframe(splits["inner_val"]), np.array(splits["inner_val"]["labels"])
df_test, y_test = as_dataframe(splits["test"]), np.array(splits["test"]["labels"])


def tta_probs(model, df, img_size, prep):
    acc = []
    for fn in TTA.values():
        kw = ({"preprocessing_function": lambda a, f=fn: densenet_preprocess(f(a))}
              if prep == "densenet" else
              {"preprocessing_function": fn, "rescale": 1.0 / 255})
        gen = ImageDataGenerator(**kw).flow_from_dataframe(
            df, directory=None, x_col="filename", y_col="class", classes=CLASS_NAMES,
            class_mode="binary", target_size=(img_size, img_size), batch_size=BATCH,
            shuffle=False, validate_filenames=False)
        acc.append(model.predict(gen, verbose=0).flatten())
    return np.stack(acc).mean(axis=0)


if os.path.exists(PROBS_NPZ):
    z = np.load(PROBS_NPZ)
    P = {k: z[k] for k in z.files}
    print("[info] reusing cached TTA probabilities", flush=True)
else:
    P = {}
    for key, path, size, prep in MODELS:
        print(f"[info] scoring {key}", flush=True)
        m = tf.keras.models.load_model(path, compile=False)
        P[f"{key}_val"] = tta_probs(m, df_val, size, prep)
        P[f"{key}_test"] = tta_probs(m, df_test, size, prep)
        tf.keras.backend.clear_session()
    np.savez(PROBS_NPZ, **P)

W = 0.25  # ensemble weight fitted on inner_val by build_best_model.py
val_ens = W * P["cnn_v2_aug_val"] + (1 - W) * P["densenet_aug_val"]
test_ens = W * P["cnn_v2_aug_test"] + (1 - W) * P["densenet_aug_test"]


def report(y, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred)
    missed, false_al = int(cm[0][1]), int(cm[1][0])
    sens = cm[0][0] / cm[0].sum()      # P(flag | truly parasitized)
    spec = cm[1][1] / cm[1].sum()
    return {"threshold": float(thr), "accuracy": float(accuracy_score(y, pred)),
            "sensitivity": float(sens), "specificity": float(spec),
            "missed_infections": missed, "false_alarms": false_al,
            "total_errors": missed + false_al}


def thr_for_sensitivity(y, p, target):
    """Smallest threshold on inner_val achieving >= target sensitivity for Parasitized."""
    pos = np.sort(p[y == 0])                      # scores of truly-parasitized cells
    idx = int(np.floor(target * len(pos)))
    idx = min(idx, len(pos) - 1)
    return float(np.nextafter(pos[idx], 1.0))


print(f"\n{'Operating point':28s} {'thr':>6s} {'Accuracy':>9s} {'Sens':>7s} {'Spec':>7s} "
      f"{'Missed':>7s} {'FalseAl':>8s} {'Errors':>7s}")
print("-" * 92)

rows = {}
for label, thr in [("accuracy-optimal (0.55)", 0.55)]:
    rows[label] = report(y_test, test_ens, thr)

for target in (0.97, 0.98, 0.99, 0.995):
    thr = thr_for_sensitivity(y_val, val_ens, target)
    rows[f"sensitivity target {target:.1%}"] = report(y_test, test_ens, thr)

for label, r in rows.items():
    print(f"{label:28s} {r['threshold']:>6.3f} {r['accuracy']*100:>8.2f}% "
          f"{r['sensitivity']*100:>6.2f}% {r['specificity']*100:>6.2f}% "
          f"{r['missed_infections']:>7d} {r['false_alarms']:>8d} {r['total_errors']:>7d}")

print(f"\nensemble test ROC-AUC: {roc_auc_score(y_test, test_ens):.4f}")

with open(os.path.join(REPORTS_DIR, "clinical_operating_points.json"), "w") as f:
    json.dump(rows, f, indent=2)
print(f"[done] -> {os.path.join(REPORTS_DIR, 'clinical_operating_points.json')}")
