"""
Old CNN v1 vs the 72/8/20 retrain, on the identical 5,510 held-out images.

Every number here is recomputed from raw per-image probabilities through one shared
metric function, rather than copied from the JSONs the two runs happened to write. That
removes any chance of a definition mismatch (macro vs binary F1, which class counts as
positive) masquerading as a real difference.

The comparison has a built-in asymmetry that has to be handled explicitly:

  the retrain   has a clean inner_val, so a threshold fitted there and applied to test is
                a legitimate operating point.
  the old runs  used the test set for early stopping and checkpoint selection. Fitting a
                threshold for them would have to happen on the test set too, which is why
                new things/final_report.py refused to quote tuned numbers for them.

Reporting the retrain at a tuned threshold against the old models at 0.5 would therefore
flatter the retrain. So the old models are ALSO shown at their test-optimal threshold --
a number they cannot honestly claim, computed here only as an upper bound. If the retrain
holds up against that, the conclusion is safe in the conservative direction.

No TensorFlow: this reads stored probabilities, so it runs on the host despite Smart App
Control blocking TF.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from splits_loader import load_splits

OLD_JSON = os.path.join(ROOT, "new things", "reports", "new_models_comparison.json")
NEW_NPZ = os.path.join(HERE, "reports", "cnn_v1_new_split_probs.npz")
OUT_JSON = os.path.join(HERE, "reports", "cnn_v1_old_vs_new.json")

splits = load_splits()
y = np.array(splits["test"]["labels"])
y_val = np.array(splits["inner_val"]["labels"])

old = json.load(open(OLD_JSON))
z = np.load(NEW_NPZ)

# Alignment is the whole basis of a paired comparison, so it is asserted, not assumed.
assert np.array_equal(np.array(z["y_test"]), y), "retrain scored a different test ordering"
for k in ("cnn_v1", "cnn_v1_retrained"):
    assert np.array_equal(np.array(old[k]["true_labels"]), y), f"{k} ordering mismatch"

P = {
    "CNN v1 baseline (80/20)": np.array(old["cnn_v1"]["raw_preds"]),
    "CNN v1 retrained (80/20)": np.array(old["cnn_v1_retrained"]["raw_preds"]),
    "CNN v1 (72/8/20, clean)": z["test"],
}
CLEAN = "CNN v1 (72/8/20, clean)"


def ece(p, yy, bins=10):
    """Expected calibration error. p is P(Uninfected); confidence is max(p, 1-p)."""
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == yy).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            total += m.sum() / len(p) * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def metrics(p, thr, yy=y):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(yy, pred)
    return {
        "threshold": round(float(thr), 4),
        "accuracy": float(accuracy_score(yy, pred)),
        "roc_auc": float(roc_auc_score(yy, p)),
        "f1_macro": float(f1_score(yy, pred, average="macro")),
        "sensitivity": float(cm[0][0] / cm[0].sum()),   # recall on Parasitized (class 0)
        "specificity": float(cm[1][1] / cm[1].sum()),
        "missed_infections": int(cm[0][1]),
        "false_alarms": int(cm[1][0]),
        "total_errors": int(cm[0][1] + cm[1][0]),
        "log_loss": float(log_loss(yy, np.clip(p, 1e-7, 1 - 1e-7))),
        "ece": ece(p, yy),
    }


def best_threshold(p, yy):
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[int(np.argmax([accuracy_score(yy, (p >= t).astype(int)) for t in grid]))])


def mcnemar(pa, pb, ta, tb):
    a = (pa >= ta).astype(int) == y
    b = (pb >= tb).astype(int) == y
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    if n01 + n10 == 0:
        return n10, n01, 1.0
    return n10, n01, float(binomtest(n10, n01 + n10, 0.5).pvalue)


def boot_delta(pa, pb, ta, tb, n=2000, seed=0):
    """Bootstrap CI on the accuracy difference, resampling images (paired)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(accuracy_score(y[i], (pa[i] >= ta).astype(int))
                 - accuracy_score(y[i], (pb[i] >= tb).astype(int)))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


results = {"test_n": int(len(y))}
W = 26

# ---------------------------------------------------------------- 1. default cutoff
print("=" * 112)
print(f"1. LIKE FOR LIKE - threshold 0.5, all three models, same {len(y):,} images")
print("=" * 112)
print(f"{'Model':{W}s} {'Acc':>8s} {'AUROC':>8s} {'F1':>7s} {'Sens':>7s} {'Spec':>7s} "
      f"{'Missed':>7s} {'FalseAl':>8s} {'Errors':>7s} {'ECE':>7s}")
print("-" * 112)
at05 = {}
for name, p in P.items():
    m = metrics(p, 0.5)
    at05[name] = m
    print(f"{name:{W}s} {m['accuracy']*100:>7.2f}% {m['roc_auc']:>8.4f} {m['f1_macro']:>7.4f} "
          f"{m['sensitivity']*100:>6.2f}% {m['specificity']*100:>6.2f}% "
          f"{m['missed_infections']:>7d} {m['false_alarms']:>8d} {m['total_errors']:>7d} "
          f"{m['ece']:>7.4f}")
results["at_0.5"] = at05

# ---------------------------------------------------------------- 2. best operating point
thr_clean = best_threshold(z["val"], y_val)     # fitted on inner_val -- legitimate
print("\n" + "=" * 112)
print("2. EACH MODEL AT ITS BEST ACCURACY THRESHOLD")
print("=" * 112)
print(f"   retrain : threshold {thr_clean:.2f} fitted on inner_val (2,204 held-out images) "
      "-> legitimate")
print("   old     : threshold fitted on the TEST set itself -> NOT claimable, shown as an "
      "upper bound")
print("-" * 112)
print(f"{'Model':{W}s} {'thr':>6s} {'source':>10s} {'Acc':>8s} {'F1':>7s} {'Sens':>7s} "
      f"{'Spec':>7s} {'Missed':>7s} {'FalseAl':>8s} {'Errors':>7s}")
print("-" * 112)
best = {}
for name, p in P.items():
    if name == CLEAN:
        thr, src = thr_clean, "inner_val"
    else:
        thr, src = best_threshold(p, y), "TEST(!)"
    m = metrics(p, thr)
    m["threshold_source"] = src
    best[name] = m
    print(f"{name:{W}s} {thr:>6.2f} {src:>10s} {m['accuracy']*100:>7.2f}% {m['f1_macro']:>7.4f} "
          f"{m['sensitivity']*100:>6.2f}% {m['specificity']*100:>6.2f}% "
          f"{m['missed_infections']:>7d} {m['false_alarms']:>8d} {m['total_errors']:>7d}")
results["at_best"] = best

# ---------------------------------------------------------------- 3. is it significant
print("\n" + "=" * 112)
print("3. PAIRED TESTS - retrain vs each old model (threshold 0.5 for both)")
print("=" * 112)
results["paired"] = {}
for name in P:
    if name == CLEAN:
        continue
    n10, n01, pv = mcnemar(P[CLEAN], P[name], 0.5, 0.5)
    lo, hi = boot_delta(P[CLEAN], P[name], 0.5, 0.5)
    delta = at05[CLEAN]["accuracy"] - at05[name]["accuracy"]
    results["paired"][name] = {"retrain_wins": n10, "old_wins": n01, "p_value": pv,
                               "delta_accuracy": delta, "delta_ci95": [lo, hi]}
    print(f"  vs {name:{W}s} retrain wins {n10:>4d} | old wins {n01:>4d} | p={pv:.4f} "
          f"| delta {delta*100:+.2f} pts, 95% CI [{lo*100:+.2f}, {hi*100:+.2f}]")
    print(f"  {'':{W+3}s} -> {'SIGNIFICANT' if pv < 0.05 else 'not significant'}; CI "
          f"{'excludes' if lo > 0 or hi < 0 else 'includes'} zero")

# ---------------------------------------------------------------- 4. ranking quality
print("\n" + "=" * 112)
print("4. RANKING AND CALIBRATION - threshold-independent, so no tuning asymmetry")
print("=" * 112)
print(f"{'Model':{W}s} {'AUROC':>8s} {'log loss':>10s} {'ECE':>8s}")
print("-" * 112)
for name in P:
    m = at05[name]
    print(f"{name:{W}s} {m['roc_auc']:>8.4f} {m['log_loss']:>10.4f} {m['ece']:>8.4f}")

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n[done] -> {OUT_JSON}")
