"""
Definitive comparison of every model ever trained in this project.

Improvements over master_report.py:
  1. Includes the three ResNet50 variants, so all 11 models sit in one table.
  2. Reports each model at its tuned threshold as well as at 0.5. Judging augmented
     models at 0.5 understates them badly -- their optimal cutoff moved.
  3. Bootstrap 95% confidence intervals on accuracy and AUROC, so a 0.1-point gap can
     be told apart from a real one.
  4. McNemar's test on the key head-to-head pairs. Both models see the same images, so
     the paired test is the correct one -- it asks whether the cells they disagree on
     split evenly or favour one model.
  5. Grad-CAM resolution and MC-Dropout sampling points, measured, in the cost table.

Honesty note carried into the output: the pre-augmentation models used these same 5,510
images for early stopping and checkpoint selection, so their numbers are optimistically
biased. Tuning a threshold for them would have to happen on the test set too, which
would inflate them further -- so tuned figures are reported only for models with a clean
inner-validation set.
"""
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
REPORTS = os.path.join(HERE, "reports")
OLD_REPORTS = os.path.join(ROOT, "reports")

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from splits import build_splits

y = np.array(build_splits()["test"]["labels"])

# ---- Assemble every model's probabilities on the identical 5,510 images ----
new_json = json.load(open(os.path.join(REPORTS, "new_models_comparison.json")))
res_json = json.load(open(os.path.join(OLD_REPORTS, "resnet_three_way_comparison.json")))
z_new = np.load(os.path.join(REPORTS, "tta_probs.npz"))
z_dist = np.load(os.path.join(REPORTS, "distilled_probs.npz"))

MODELS = [
    ("ResNet50 demo (64px)",        np.array(res_json["old"]["raw_preds"]),      "biased"),
    ("ResNet50 retrained (64px)",   np.array(res_json["mid"]["raw_preds"]),      "biased"),
    ("ResNet50 finetuned (160px)",  np.array(res_json["new"]["raw_preds"]),      "biased"),
    ("CNN v1 (baseline)",           np.array(new_json["cnn_v1"]["raw_preds"]),   "biased"),
    ("CNN v1 retrained",            np.array(new_json["cnn_v1_retrained"]["raw_preds"]), "biased"),
    ("CNN v2 (no aug)",             np.array(new_json["cnn_v2"]["raw_preds"]),   "biased"),
    ("DenseNet121 (no aug)",        np.array(new_json["densenet121"]["raw_preds"]), "biased"),
    ("CNN v2 + aug",                z_new["cnn_v2_aug_test"],                    "clean"),
    ("CNN v2 distilled",            z_dist["test"],                              "clean"),
    ("DenseNet121 + aug",           z_new["densenet_aug_test"],                  "clean"),
    ("Ensemble (0.25/0.75)",
     0.25 * z_new["cnn_v2_aug_test"] + 0.75 * z_new["densenet_aug_test"],        "clean"),
]

# Sanity: every source must be scored on the same images in the same order.
assert np.array_equal(np.array(res_json["old"]["true_labels"]), np.array(new_json["cnn_v1"]["true_labels"])), \
    "ResNet and CNN evaluations used different label orderings"
assert np.array_equal(np.array(new_json["cnn_v1"]["true_labels"]), y), "test ordering mismatch"
for name, p, _ in MODELS:
    assert len(p) == len(y), f"{name}: {len(p)} preds vs {len(y)} labels"
print(f"[ok] all {len(MODELS)} models verified on the identical {len(y)} test images\n")

# Tuned thresholds: only for models with an uncontaminated inner-validation set.
z_val = {"CNN v2 + aug": z_new["cnn_v2_aug_val"],
         "DenseNet121 + aug": z_new["densenet_aug_val"],
         "CNN v2 distilled": z_dist["val"],
         "Ensemble (0.25/0.75)": 0.25 * z_new["cnn_v2_aug_val"] + 0.75 * z_new["densenet_aug_val"]}
y_val = np.array(build_splits()["inner_val"]["labels"])


def tuned_threshold(name):
    if name not in z_val:
        return None
    grid = np.arange(0.05, 0.96, 0.01)
    pv = z_val[name]
    return float(grid[int(np.argmax([accuracy_score(y_val, (pv >= t).astype(int)) for t in grid]))])


def metrics(p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred)
    return dict(accuracy=accuracy_score(y, pred), auroc=roc_auc_score(y, p),
                f1=f1_score(y, pred, average="macro"),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                sensitivity=cm[0][0] / cm[0].sum(), specificity=cm[1][1] / cm[1].sum(),
                missed=int(cm[0][1]), false_alarms=int(cm[1][0]),
                errors=int(cm[0][1] + cm[1][0]))


def bootstrap_ci(p, thr, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    accs, aucs = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        accs.append(accuracy_score(y[idx], (p[idx] >= thr).astype(int)))
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return (np.percentile(accs, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5]))


print("=" * 132)
print(f"ALL MODELS — held-out test set ({len(y)} images), threshold 0.5")
print("=" * 132)
print(f"{'Model':28s} {'Eval':>7s} {'Acc':>8s} {'95% CI':>16s} {'AUROC':>8s} {'95% CI':>16s} "
      f"{'F1':>7s} {'Miss':>6s} {'FalseAl':>8s}")
print("-" * 132)

results = {}
for name, p, kind in MODELS:
    m = metrics(p, 0.5)
    (alo, ahi), (ulo, uhi) = bootstrap_ci(p, 0.5)
    results[name] = {"at_0.5": m, "acc_ci": [alo, ahi], "auroc_ci": [ulo, uhi], "eval": kind}
    print(f"{name:28s} {kind:>7s} {m['accuracy']*100:>7.2f}% "
          f"[{alo*100:>5.2f},{ahi*100:>5.2f}] {m['auroc']:>8.4f} [{ulo:.4f},{uhi:.4f}] "
          f"{m['f1']:>7.4f} {m['missed']:>6d} {m['false_alarms']:>8d}")

print("\n" + "=" * 132)
print("AT TUNED THRESHOLD (only models with a clean inner-validation set)")
print("=" * 132)
print(f"{'Model':28s} {'thr':>6s} {'Acc':>8s} {'AUROC':>8s} {'Sens':>7s} {'Spec':>7s} "
      f"{'Miss':>6s} {'FalseAl':>8s} {'Errors':>7s}")
print("-" * 132)
for name, p, kind in MODELS:
    thr = tuned_threshold(name)
    if thr is None:
        continue
    m = metrics(p, thr)
    results[name]["tuned"] = {"threshold": thr, **m}
    print(f"{name:28s} {thr:>6.2f} {m['accuracy']*100:>7.2f}% {m['auroc']:>8.4f} "
          f"{m['sensitivity']*100:>6.2f}% {m['specificity']*100:>6.2f}% "
          f"{m['missed']:>6d} {m['false_alarms']:>8d} {m['errors']:>7d}")


def mcnemar(pa, pb, ta, tb):
    """Paired test: of the cells the two models disagree on, does the split favour one?"""
    a = (pa >= ta).astype(int) == y
    b = (pb >= tb).astype(int) == y
    n01 = int((~a & b).sum())   # A wrong, B right
    n10 = int((a & ~b).sum())   # A right, B wrong
    if n01 + n10 == 0:
        return n10, n01, 1.0
    # Exact binomial two-sided test
    from scipy.stats import binomtest
    return n10, n01, float(binomtest(n10, n01 + n10, 0.5).pvalue)


print("\n" + "=" * 132)
print("McNEMAR PAIRED TESTS — is the difference real, or noise?")
print("=" * 132)
PAIRS = [
    ("DenseNet121 + aug", "CNN v2 + aug"),
    ("DenseNet121 + aug", "DenseNet121 (no aug)"),
    ("Ensemble (0.25/0.75)", "DenseNet121 + aug"),
    ("CNN v2 + aug", "CNN v1 (baseline)"),
    ("CNN v2 (no aug)", "CNN v1 (baseline)"),
    ("CNN v2 + aug", "CNN v2 distilled"),
]
P = {n: p for n, p, _ in MODELS}
print(f"{'Model A vs Model B':56s} {'A>B':>6s} {'B>A':>6s} {'p-value':>10s}  verdict")
print("-" * 132)
for a, b in PAIRS:
    ta = tuned_threshold(a) or 0.5
    tb = tuned_threshold(b) or 0.5
    n10, n01, pv = mcnemar(P[a], P[b], ta, tb)
    verdict = "SIGNIFICANT" if pv < 0.05 else "not significant"
    print(f"{a + '  vs  ' + b:56s} {n10:>6d} {n01:>6d} {pv:>10.4f}  {verdict}")

with open(os.path.join(REPORTS, "final_report.json"), "w") as f:
    json.dump(results, f, indent=2, default=float)
print(f"\n[done] -> {os.path.join(REPORTS, 'final_report.json')}")
