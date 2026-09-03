"""
Score the retrained CNN v1 on the held-out test set, once.

This is the first time a CNN v1 has been scored on images that played no part in its own
early stopping or checkpoint selection. Two things follow from that:

  1. The headline number is directly comparable to the "clean eval" rows in
     new things/RESULTS.md (CNN v2 + aug, DenseNet121 + aug, the ensemble), which the
     old 94.83% was not.

  2. Threshold tuning becomes legitimate. For the old CNN v1 a tuned threshold would
     have had to be fitted on the test set itself, so final_report.py deliberately
     refused to quote one. Here the threshold is fitted on inner_val and only then
     applied to test, which is the same discipline build_best_model.py uses.

Metric definitions, bootstrap CI procedure and the McNemar test are copied from
new things/final_report.py so the rows drop straight into that table. Note the label
convention inherited from flow_from_directory: Parasitized=0, Uninfected=1, so a
"missed infection" is a true-0 predicted 1, and sensitivity is recall on class 0.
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

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from splits_loader import load_splits, as_dataframe, CLASS_NAMES

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
OLD_COMPARISON = os.path.join(ROOT, "new things", "reports", "new_models_comparison.json")

# Prefer the native Keras format and fall back to the legacy HDF5 copy. Training writes
# both from the same restored-best weights, so either is correct; .keras is the one Keras
# 3 round-trips without a deprecation path.
MODEL_PATH = next(
    (p for p in (os.path.join(MODELS_DIR, "cnn_v1_new_split.keras"),
                 os.path.join(MODELS_DIR, "cnn_v1_new_split.h5")) if os.path.exists(p)),
    os.path.join(MODELS_DIR, "cnn_v1_new_split.keras"))
PROBS_NPZ = os.path.join(REPORTS_DIR, "cnn_v1_new_split_probs.npz")
RESULTS_JSON = os.path.join(REPORTS_DIR, "cnn_v1_new_split_results.json")

IMG_SIZE = 64
BATCH = 64

splits = load_splits()
y_val = np.array(splits["inner_val"]["labels"])
y_test = np.array(splits["test"]["labels"])


def predict(model, split):
    """Probabilities in split order. shuffle=False is what keeps them aligned to y."""
    gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_dataframe(
        as_dataframe(split), directory=None, x_col="filename", y_col="class",
        classes=CLASS_NAMES, class_mode="binary",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
        shuffle=False, validate_filenames=False)
    return model.predict(gen, verbose=0).flatten()


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred)
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "sensitivity": float(cm[0][0] / cm[0].sum()),
        "specificity": float(cm[1][1] / cm[1].sum()),
        "confusion_matrix": cm.tolist(),
        "missed_infections": int(cm[0][1]),
        "false_alarms": int(cm[1][0]),
        "total_errors": int(cm[0][1] + cm[1][0]),
    }


def accuracy_threshold(y, p):
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[int(np.argmax([accuracy_score(y, (p >= t).astype(int)) for t in grid]))])


def sensitivity_threshold(y, p, target=0.98):
    """Highest cutoff still catching `target` of the parasitized cases on this split."""
    pos = np.sort(p[y == 0])
    idx = min(int(np.floor(target * len(pos))), len(pos) - 1)
    return float(np.nextafter(pos[idx], 1.0))


def bootstrap_ci(y, p, thr, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    accs, aucs = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        accs.append(accuracy_score(y[idx], (p[idx] >= thr).astype(int)))
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(accs, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5])


def mcnemar(y, pa, pb, ta, tb):
    """Paired test: of the images the two models disagree on, does the split favour one?"""
    a = (pa >= ta).astype(int) == y
    b = (pb >= tb).astype(int) == y
    n01 = int((~a & b).sum())   # A wrong, B right
    n10 = int((a & ~b).sum())   # A right, B wrong
    if n01 + n10 == 0:
        return n10, n01, 1.0
    from scipy.stats import binomtest
    return n10, n01, float(binomtest(n10, n01 + n10, 0.5).pvalue)


# ---- Score ----
assert os.path.exists(MODEL_PATH), f"{MODEL_PATH} not found -- run train_cnn_v1.py first"
print(f"[info] loading {MODEL_PATH}", flush=True)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print(f"[info] params {model.count_params():,}", flush=True)

print(f"[info] scoring inner_val ({len(y_val)}) and test ({len(y_test)})", flush=True)
p_val = predict(model, splits["inner_val"])
p_test = predict(model, splits["test"])
np.savez(PROBS_NPZ, val=p_val, test=p_test, y_val=y_val, y_test=y_test)

# Thresholds are fitted on inner_val ONLY, then applied to test unchanged.
thr_acc = accuracy_threshold(y_val, p_val)
thr_sens = sensitivity_threshold(y_val, p_val, 0.98)
print(f"[fit ] inner_val accuracy-optimal threshold : {thr_acc:.3f}", flush=True)
print(f"[fit ] inner_val 98%-sensitivity threshold  : {thr_sens:.3f}", flush=True)

results = {
    "model": "CNN v1 retrained on 72/8/20 split",
    "model_path": MODEL_PATH,
    "eval": "clean (inner_val drove early stopping; test never seen)",
    "test_n": int(len(y_test)),
    "inner_val": {
        "at_0.5": metrics(y_val, p_val, 0.5),
        "threshold_accuracy_optimal": thr_acc,
        "threshold_sens98": thr_sens,
    },
    "test": {
        "at_0.5": metrics(y_test, p_test, 0.5),
        "at_accuracy_threshold": metrics(y_test, p_test, thr_acc),
        "at_sens98_threshold": metrics(y_test, p_test, thr_sens),
    },
}

(alo, ahi), (ulo, uhi) = bootstrap_ci(y_test, p_test, 0.5)
results["test"]["at_0.5"]["accuracy_ci95"] = [float(alo), float(ahi)]
results["test"]["at_0.5"]["roc_auc_ci95"] = [float(ulo), float(uhi)]

print("\n" + "=" * 104)
print(f"HELD-OUT TEST SET ({len(y_test)} images, never used for training, early stopping "
      "or threshold tuning)")
print("=" * 104)
print(f"{'Configuration':30s} {'thr':>6s} {'Acc':>8s} {'AUC':>8s} {'F1':>7s} {'Sens':>7s} "
      f"{'Spec':>7s} {'Missed':>7s} {'FalseAl':>8s} {'Errors':>7s}")
print("-" * 104)
for label, key in (("default cutoff", "at_0.5"),
                   ("inner_val accuracy-tuned", "at_accuracy_threshold"),
                   ("inner_val 98% sensitivity", "at_sens98_threshold")):
    r = results["test"][key]
    print(f"{label:30s} {r['threshold']:>6.3f} {r['accuracy']*100:>7.2f}% {r['roc_auc']:>8.4f} "
          f"{r['f1_macro']:>7.4f} {r['sensitivity']*100:>6.2f}% {r['specificity']*100:>6.2f}% "
          f"{r['missed_infections']:>7d} {r['false_alarms']:>8d} {r['total_errors']:>7d}")
print(f"\naccuracy 95% CI {alo*100:.2f}% - {ahi*100:.2f}%   |   "
      f"AUROC 95% CI {ulo:.4f} - {uhi:.4f}   (1,000 bootstrap resamples, thr 0.5)")

# ---- Against the old, biased CNN v1 on the identical images ----
if os.path.exists(OLD_COMPARISON):
    old = json.load(open(OLD_COMPARISON))
    for key, label in (("cnn_v1", "CNN v1 baseline (80/20, biased)"),
                       ("cnn_v1_retrained", "CNN v1 retrained (80/20, biased)")):
        if key not in old:
            continue
        p_old = np.array(old[key]["raw_preds"])
        assert np.array_equal(np.array(old[key]["true_labels"]), y_test), \
            f"{key} was scored on a different test ordering"
        m_old = metrics(y_test, p_old, 0.5)
        n10, n01, pv = mcnemar(y_test, p_test, p_old, 0.5, 0.5)
        results.setdefault("comparisons", {})[key] = {
            "label": label, "old_at_0.5": m_old,
            "mcnemar": {"new_wins": n10, "old_wins": n01, "p_value": pv},
        }

    print("\n" + "=" * 104)
    print("SAME 5,510 IMAGES — clean retrain vs the optimistically biased originals "
          "(both at threshold 0.5)")
    print("=" * 104)
    print(f"{'Model':38s} {'Eval':>8s} {'Acc':>8s} {'AUC':>8s} {'Missed':>7s} {'FalseAl':>8s}")
    print("-" * 104)
    new05 = results["test"]["at_0.5"]
    for key, c in results.get("comparisons", {}).items():
        o = c["old_at_0.5"]
        print(f"{c['label']:38s} {'biased':>8s} {o['accuracy']*100:>7.2f}% {o['roc_auc']:>8.4f} "
              f"{o['missed_infections']:>7d} {o['false_alarms']:>8d}")
    print(f"{'CNN v1 retrained (72/8/20, this run)':38s} {'CLEAN':>8s} "
          f"{new05['accuracy']*100:>7.2f}% {new05['roc_auc']:>8.4f} "
          f"{new05['missed_infections']:>7d} {new05['false_alarms']:>8d}")

    print("\nMcNemar paired tests (do the disagreements favour one model?)")
    print("-" * 104)
    for key, c in results.get("comparisons", {}).items():
        mc = c["mcnemar"]
        delta = new05["accuracy"] - c["old_at_0.5"]["accuracy"]
        verdict = "SIGNIFICANT" if mc["p_value"] < 0.05 else "not significant"
        print(f"  new vs {c['label']:34s} new wins {mc['new_wins']:>4d} | "
              f"old wins {mc['old_wins']:>4d} | p={mc['p_value']:.4f}  {verdict}"
              f"   (delta {delta*100:+.2f} pts)")
    # The delta measures selection bias in the OLD numbers, so it is reported rather than
    # editorialised. A drop would mean the old figures were inflated by choosing their
    # checkpoint on the very images they were quoted on; no significant change means that
    # bias was too small to detect on this architecture, which is itself a finding.
    sig = [c for c in results.get("comparisons", {}).values() if c["mcnemar"]["p_value"] < 0.05]
    deltas = [new05["accuracy"] - c["old_at_0.5"]["accuracy"]
              for c in results.get("comparisons", {}).values()]
    if not sig:
        print(f"\nNo significant difference from the biased originals "
              f"(deltas {min(deltas)*100:+.2f} to {max(deltas)*100:+.2f} pts, all p>=0.05).")
        print("  Selection bias was not detectable for this architecture -- the clean number "
              "\n  stands in for the old one rather than replacing an inflated figure.")
    elif max(deltas) < 0:
        print(f"\nThe clean number is lower by {abs(max(deltas))*100:.2f}-"
              f"{abs(min(deltas))*100:.2f} pts. That is the expected direction, not a "
              "\n  regression: the old figures were inflated by selecting the checkpoint on "
              "\n  the very images they were quoted on.")
    else:
        print(f"\nSignificant difference, deltas {min(deltas)*100:+.2f} to "
              f"{max(deltas)*100:+.2f} pts. See the McNemar rows above.")

    # inner_val -> test gap: how much THIS run would have been inflated had it reported
    # the set it selected on, which is the like-for-like measure of the bias avoided.
    iv = results["inner_val"]["at_0.5"]["accuracy"]
    print(f"\nSelection-set inflation avoided: this run scores {iv*100:.2f}% on the "
          f"inner_val it\n  selected against vs {new05['accuracy']*100:.2f}% on held-out test "
          f"-- a {(iv - new05['accuracy'])*100:.2f}-point gap.")
else:
    print(f"\n[warn] {OLD_COMPARISON} missing -- skipped the old-vs-new comparison")

with open(RESULTS_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n[done] probs   -> {PROBS_NPZ}", flush=True)
print(f"[done] results -> {RESULTS_JSON}", flush=True)
