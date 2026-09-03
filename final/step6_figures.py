"""
Step 6 -- every figure and every table the paper needs, from the JSON the earlier steps
wrote.

This script computes nothing new. Steps 2-5 own the numbers; this one only draws them.
Keeping that boundary means a figure can never disagree with the table beside it, which is
the failure mode when plotting code recomputes metrics inline.

Figure conventions, applied everywhere:

  * One colour per model, fixed across every figure, from a validated categorical palette
    (see common.MODEL_COLORS for why those five steps and not others).
  * Identity is never carried by colour alone -- line charts also vary linestyle and
    marker, and bars carry direct value labels.
  * Sequential magnitude (confusion cells, agreement heatmaps) uses one hue light-to-dark.
    Triage zones use the reserved status palette, because GREEN/YELLOW/RED are states
    rather than series.
  * Everything is written as PNG (for the README) and PDF (vector, for LaTeX).

Tables are emitted twice: GitHub-flavoured Markdown for the repo, and LaTeX booktabs
bodies ready to paste into the manuscript.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np


def have(name):
    return os.path.exists(os.path.join(C.REPORTS_DIR, name))


def pct(x, nd=2):
    return "--" if x is None else ("%.*f%%" % (nd, 100 * x))


def label_bars(ax, bars, values, fmt="%.2f", fontsize=7, dy=0.0):
    """Direct value labels. Required, not decorative: two palette steps sit near the 3:1
    contrast line, and the labels are the relief that makes them legible anyway."""
    for b, v in zip(bars, values):
        if v is None:
            continue
        ax.annotate(fmt % v, (b.get_x() + b.get_width() / 2, b.get_height() + dy),
                    ha="center", va="bottom", fontsize=fontsize, color=C.INK)


# =======================================================================================
# Dataset figures
# =======================================================================================
def fig_dataset(splits):
    import matplotlib.pyplot as plt

    counts = {s: {"Parasitized": sum(1 for y in splits[s]["labels"] if y == C.PARASITIZED),
                  "Uninfected": sum(1 for y in splits[s]["labels"] if y == C.UNINFECTED)}
              for s in C.SPLIT_NAMES}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    names = ["train", "inner_val", "test"]
    pretty = ["Train\n(72%)", "Inner-val\n(8%)", "Held-out test\n(20%)"]
    x = np.arange(len(names))
    w = 0.38
    par = [counts[n]["Parasitized"] for n in names]
    uni = [counts[n]["Uninfected"] for n in names]
    b1 = ax1.bar(x - w / 2, par, w, label="Parasitized", color=C.MODEL_COLORS["cnn_v1"])
    b2 = ax1.bar(x + w / 2, uni, w, label="Uninfected", color=C.MODEL_COLORS["densenet121"])
    label_bars(ax1, b1, par, fmt="%d", fontsize=8)
    label_bars(ax1, b2, uni, fmt="%d", fontsize=8)
    ax1.set_xticks(x); ax1.set_xticklabels(pretty)
    ax1.set_ylabel("Images")
    ax1.set_title("Three-way split, 27,558 NIH cell images")
    ax1.set_ylim(0, max(par + uni) * 1.18)
    ax1.legend(loc="upper right")

    # The class balance is exactly 50/50 in every split, which is worth showing once
    # because it is why plain accuracy is a defensible headline metric here at all.
    total = [counts[n]["Parasitized"] + counts[n]["Uninfected"] for n in names]
    ax2.barh(["Total"], [sum(par)], color=C.MODEL_COLORS["cnn_v1"], label="Parasitized")
    ax2.barh(["Total"], [sum(uni)], left=[sum(par)],
             color=C.MODEL_COLORS["densenet121"], label="Uninfected")
    for frac, xpos in ((sum(par), sum(par) / 2), (sum(uni), sum(par) + sum(uni) / 2)):
        ax2.annotate("%d\n(%.1f%%)" % (frac, 100 * frac / sum(total)), (xpos, 0),
                     ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax2.set_xlim(0, sum(total))
    ax2.set_yticks([])
    ax2.grid(False)
    ax2.set_title("Class balance across the full dataset")
    ax2.set_xlabel("Images")

    fig.tight_layout()
    C.save_fig(fig, "fig01_dataset_split")


def fig_samples(splits, n=6):
    """A strip of real cells from each class, so the paper shows what the task looks like."""
    import matplotlib.pyplot as plt
    from tensorflow.keras.preprocessing.image import load_img

    rng = np.random.default_rng(C.SEED)
    y = np.array(splits["test"]["labels"])
    files = np.array(splits["test"]["files"])
    fig, axes = plt.subplots(2, n, figsize=(1.35 * n, 3.1))
    for row, (cls, name) in enumerate([(C.PARASITIZED, "Parasitized"),
                                       (C.UNINFECTED, "Uninfected")]):
        idx = rng.choice(np.where(y == cls)[0], n, replace=False)
        for col, i in enumerate(idx):
            ax = axes[row, col]
            ax.imshow(load_img(files[i], target_size=(96, 96)))
            ax.axis("off")
            if col == 0:
                ax.text(-0.16, 0.5, name, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=9, weight="bold")
    fig.suptitle("Sample cells from the held-out test set", fontsize=11)
    fig.tight_layout()
    C.save_fig(fig, "fig02_sample_images")


# =======================================================================================
# Training curves
# =======================================================================================
def fig_training_curves():
    import matplotlib.pyplot as plt
    import json

    sources = {
        "cnn_v1": os.path.join(C.ROOT, "retrain_new_split", "reports",
                               "cnn_v1_new_split_history.json"),
        "cnn_v2": os.path.join(C.ROOT, "new things", "reports", "cnn_v2_aug_history.json"),
        "densenet121": os.path.join(C.ROOT, "new things", "reports",
                                    "densenet_aug_history.json"),
        "resnet50": os.path.join(C.REPORTS_DIR, "resnet50_aug_history.json"),
    }
    hists = {}
    for key, path in sources.items():
        if not os.path.exists(path):
            continue
        with open(path) as f:
            raw = json.load(f)
        h = raw.get("history", raw)
        if "val_loss" in h and "loss" in h:
            hists[key] = h
    if not hists:
        print("[skip] no training histories found")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for key in [k for k in C.PLOT_ORDER if k in hists]:
        h = hists[key]
        ep = np.arange(1, len(h["loss"]) + 1)
        style = dict(color=C.MODEL_COLORS[key], linestyle=C.MODEL_LINESTYLES[key],
                     marker=C.MODEL_MARKERS[key], markersize=4, linewidth=1.8)
        axes[0].plot(ep, h["val_loss"], label=C.display_name(key), **style)
        if "val_accuracy" in h:
            axes[1].plot(ep, h["val_accuracy"], label=C.display_name(key), **style)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Inner-validation loss")
    axes[0].set_title("Validation loss (the early-stopping objective)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Inner-validation accuracy")
    axes[1].set_title("Validation accuracy")
    axes[1].legend(loc="lower right")
    axes[0].legend(loc="upper right")
    fig.suptitle("Training on the 72% train split; every curve is inner-validation, "
                 "never the test set", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig03_training_curves")


# =======================================================================================
# Classification performance
# =======================================================================================
def fig_roc_pr(ev, splits):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve

    y = np.array(splits["test"]["labels"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    for key in [k for k in C.PLOT_ORDER if k in ev["models"]]:
        p = load_tta(key)
        if p is None:
            continue
        auc = ev["models"][key]["tta_at_0.5"]["test"]["roc_auc"]
        style = dict(color=C.MODEL_COLORS[key], linestyle=C.MODEL_LINESTYLES[key],
                     linewidth=2.0)
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, label="%s (AUC %.4f)" % (C.display_name(key), auc), **style)
        # PR curve for the Parasitized class -- the clinically relevant positive.
        prec, rec, _ = precision_recall_curve(1 - y, 1.0 - p)
        ap = ev["models"][key]["tta_at_0.5"]["test"]["average_precision"]
        ax2.plot(rec, prec, label="%s (AP %.4f)" % (C.display_name(key), ap), **style)

    ax1.plot([0, 1], [0, 1], color=C.INK_MUTED, linewidth=0.9, linestyle=":")
    ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC -- held-out test set (n=5,510)")
    ax1.legend(loc="lower right", fontsize=8)
    # Zoomed axes: at AUC ~0.99 the full unit square shows nothing but a corner.
    ax1.set_xlim(-0.005, 0.30); ax1.set_ylim(0.70, 1.005)

    ax2.set_xlabel("Recall (Parasitized)"); ax2.set_ylabel("Precision (Parasitized)")
    ax2.set_title("Precision-Recall for the Parasitized class")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.set_xlim(0.70, 1.005); ax2.set_ylim(0.70, 1.005)
    fig.tight_layout()
    C.save_fig(fig, "fig04_roc_pr_curves")


def load_tta(key):
    path = os.path.join(C.PROBS_DIR, "%s_probs.npz" % key)
    if not os.path.exists(path):
        return None
    return np.load(path)["test"].mean(axis=0)


def fig_confusion(ev):
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.45 * len(keys), 2.9))
    axes = np.atleast_1d(axes)
    cmap = C.sequential_cmap()

    for ax, key in zip(axes, keys):
        m = ev["models"][key]["operating_points"]["headline"]["test"]
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                frac = cm[i, j] / cm[i].sum()
                ax.text(j, i, "%d\n%.1f%%" % (cm[i, j], 100 * frac), ha="center",
                        va="center", fontsize=8,
                        color="white" if frac > 0.5 else C.INK)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Para.", "Uninf."], fontsize=8)
        ax.set_yticklabels(["Para.", "Uninf."], fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("True", fontsize=8)
        ax.set_title("%s\nacc %.2f%% @ thr %.3f"
                     % (C.display_name(key), 100 * m["accuracy"], m["threshold"]),
                     fontsize=9)
        ax.grid(False)
    fig.suptitle("Confusion matrices at each model's inner-val-fitted operating point "
                 "(cells shaded by row fraction)", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig05_confusion_matrices")


def fig_accuracy_ci(ev):
    """Accuracy with bootstrap CIs -- the figure that shows which gaps are resolvable."""
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))

    for ax, (field, ci_field, title, lo) in zip(
            (ax1, ax2),
            [("accuracy", "accuracy_ci95", "Accuracy at the headline operating point", 0.90),
             ("roc_auc", "roc_auc_ci95", "ROC-AUC (threshold-independent ranking)", 0.97)]):
        vals, los, his = [], [], []
        for key in keys:
            e = ev["models"][key]
            m = e["operating_points"]["headline"]["test"] if field == "accuracy" \
                else e["tta_at_0.5"]["test"]
            ci = e["ci_at_headline"][ci_field] if field == "accuracy" \
                else e["ci_at_0.5"][ci_field]
            vals.append(m[field]); los.append(ci[0]); his.append(ci[1])
        x = np.arange(len(keys))
        bars = ax.bar(x, vals, 0.62, color=[C.MODEL_COLORS[k] for k in keys])
        ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los),
                                   np.array(his) - np.array(vals)],
                    fmt="none", ecolor=C.INK, elinewidth=1.2, capsize=4)
        for xi, v, h in zip(x, vals, his):
            ax.annotate("%.4f" % v, (xi, h), ha="center", va="bottom",
                        fontsize=8, color=C.INK)
        ax.set_xticks(x)
        ax.set_xticklabels([C.display_name(k) for k in keys], fontsize=8, rotation=12)
        ax.set_ylim(lo, 1.002)
        ax.set_title(title)
        ax.set_ylabel(field.replace("_", "-").upper() if field == "roc_auc" else "Accuracy")

    fig.suptitle("Held-out test set with 95% bootstrap intervals (2,000 resamples). "
                 "Overlapping intervals are not resolvable at n=5,510.", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig06_accuracy_with_ci")


def fig_error_breakdown(ev):
    """Missed infections vs false alarms -- the asymmetry the aggregate accuracy hides."""
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))

    for ax, point, title in ((ax1, "default", "At the default 0.5 cutoff"),
                             (ax2, "headline", "At the 98%-sensitivity operating point")):
        missed = [ev["models"][k]["operating_points"][point]["test"]["missed_infections"]
                  for k in keys]
        false = [ev["models"][k]["operating_points"][point]["test"]["false_alarms"]
                 for k in keys]
        x = np.arange(len(keys)); w = 0.38
        b1 = ax.bar(x - w / 2, missed, w, label="Missed infections",
                    color=C.ZONE_COLORS["RED"])
        b2 = ax.bar(x + w / 2, false, w, label="False alarms",
                    color=C.ZONE_COLORS["YELLOW"])
        label_bars(ax, b1, missed, fmt="%d", fontsize=8)
        label_bars(ax, b2, false, fmt="%d", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([C.display_name(k) for k in keys], fontsize=8, rotation=12)
        ax.set_ylabel("Errors out of 5,510")
        ax.set_title(title)
        ax.set_ylim(0, max(missed + false) * 1.2)
        ax.legend(loc="upper right")

    fig.suptitle("A missed infection is the clinically expensive error; the two error "
                 "types are counted separately because accuracy prices them equally.",
                 fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig07_error_breakdown")


def fig_threshold_sweep(ev, splits):
    import matplotlib.pyplot as plt
    y = np.array(splits["test"]["labels"])
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    grid = np.arange(0.02, 0.99, 0.01)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), sharex=True)
    for key in keys:
        p = load_tta(key)
        if p is None:
            continue
        acc, sens, missed = [], [], []
        for t in grid:
            pred = (p >= t).astype(int)
            acc.append(float((pred == y).mean()))
            par = y == C.PARASITIZED
            sens.append(float((pred[par] == C.PARASITIZED).mean()))
            missed.append(int(((y == C.PARASITIZED) & (pred == C.UNINFECTED)).sum()))
        style = dict(color=C.MODEL_COLORS[key], linestyle=C.MODEL_LINESTYLES[key],
                     linewidth=1.9, label=C.display_name(key))
        axes[0].plot(grid, acc, **style)
        axes[1].plot(grid, sens, **style)
        axes[2].plot(grid, missed, **style)
        thr = ev["models"][key]["operating_points"]["headline"]["threshold"]
        axes[0].axvline(thr, color=C.MODEL_COLORS[key], linewidth=0.8, alpha=0.35)

    axes[0].set_ylabel("Accuracy"); axes[0].set_title("Accuracy vs decision threshold")
    axes[1].set_ylabel("Sensitivity (Parasitized)")
    axes[1].set_title("Sensitivity vs threshold")
    axes[1].axhline(0.98, color=C.INK_MUTED, linestyle=":", linewidth=1.0)
    axes[1].annotate("98% target", (0.03, 0.982), fontsize=8, color=C.INK_MUTED)
    axes[2].set_ylabel("Missed infections"); axes[2].set_title("Missed infections vs threshold")
    for ax in axes:
        ax.set_xlabel("Threshold on P(Uninfected)")
    axes[0].legend(loc="lower center", fontsize=8)
    fig.suptitle("Vertical lines mark each model's operating point, chosen on inner-val. "
                 "Raising the threshold trades false alarms for missed infections.",
                 fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig08_threshold_sweep")


def fig_calibration(ev):
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2),
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    ax1.plot([0.5, 1], [0.5, 1], color=C.INK_MUTED, linestyle=":", linewidth=1.0,
             label="Perfect calibration")
    for key in keys:
        bins = [b for b in ev["models"][key]["calibration"]["bins"] if b["n"] > 0]
        if not bins:
            continue
        ax1.plot([b["conf"] for b in bins], [b["acc"] for b in bins],
                 color=C.MODEL_COLORS[key], linestyle=C.MODEL_LINESTYLES[key],
                 marker=C.MODEL_MARKERS[key], markersize=5, linewidth=1.8,
                 label="%s (ECE %.4f)" % (C.display_name(key),
                                          ev["models"][key]["calibration"]["ece_10bin"]))
    ax1.set_xlabel("Mean predicted confidence"); ax1.set_ylabel("Observed accuracy")
    ax1.set_title("Reliability diagram (10 equal-width confidence bins)")
    ax1.legend(loc="upper left", fontsize=8)

    ece = [ev["models"][k]["calibration"]["ece_10bin"] for k in keys]
    brier = [ev["models"][k]["calibration"]["brier"] for k in keys]
    x = np.arange(len(keys)); w = 0.38
    b1 = ax2.bar(x - w / 2, ece, w, label="ECE", color=C.MODEL_COLORS["cnn_v1"])
    b2 = ax2.bar(x + w / 2, brier, w, label="Brier", color=C.MODEL_COLORS["densenet121"])
    label_bars(ax2, b1, ece, fmt="%.3f")
    label_bars(ax2, b2, brier, fmt="%.3f")
    ax2.set_xticks(x)
    ax2.set_xticklabels([C.display_name(k) for k in keys], fontsize=8, rotation=15)
    ax2.set_title("Calibration error (lower is better)")
    ax2.legend()
    fig.tight_layout()
    C.save_fig(fig, "fig09_calibration")


def fig_cost_benefit(ev, tiny):
    """Parameters and latency against accuracy -- the deployment trade the paper argues."""
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for key in keys:
        e = ev["models"][key]
        acc = e["operating_points"]["headline"]["test"]["accuracy"]
        params = e.get("params")
        if params is None and key == "ensemble":
            params = sum(ev["models"][m].get("params", 0) for m in C.ENSEMBLE["members"])
        if params:
            ax1.scatter(params / 1e6, acc, s=150, color=C.MODEL_COLORS[key],
                        marker=C.MODEL_MARKERS[key], zorder=3,
                        edgecolor="white", linewidth=1.2)
            ax1.annotate(C.display_name(key), (params / 1e6, acc), fontsize=8,
                         xytext=(6, 4), textcoords="offset points", color=C.INK)
        if tiny and key in tiny["models"]:
            v = tiny["models"][key]["variants"].get("int8", {})
            if "latency" in v:
                ax2.scatter(v["latency"]["median_ms"], acc, s=150,
                            color=C.MODEL_COLORS[key], marker=C.MODEL_MARKERS[key],
                            zorder=3, edgecolor="white", linewidth=1.2)
                ax2.annotate("%s\n%.2f MB" % (C.display_name(key), v["size_mb"]),
                             (v["latency"]["median_ms"], acc), fontsize=8,
                             xytext=(6, -10), textcoords="offset points", color=C.INK)

    ax1.set_xscale("log")
    ax1.set_xlabel("Parameters (millions, log scale)")
    ax1.set_ylabel("Test accuracy")
    ax1.set_title("Accuracy vs model size")
    ax2.set_xlabel("INT8 TFLite latency, ms per image (batch 1, CPU)")
    ax2.set_ylabel("Test accuracy")
    ax2.set_title("Accuracy vs edge inference cost")
    fig.suptitle("Up and to the left is better in both panels.", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig10_cost_vs_accuracy")


def fig_significance(ev):
    """McNemar p-values and error overlap: which gaps are real, and why the ensemble helps."""
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    n = len(keys)
    pmat = np.full((n, n), np.nan)
    jmat = np.full((n, n), np.nan)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            k1, k2 = "%s_vs_%s" % (a, b), "%s_vs_%s" % (b, a)
            rec = ev["mcnemar"].get(k1) or ev["mcnemar"].get(k2)
            if rec:
                pmat[i, j] = rec["p_value"]
            ov = ev["error_overlap"].get(k1) or ev["error_overlap"].get(k2)
            if ov:
                jmat[i, j] = ov["jaccard"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    cmap = C.sequential_cmap()

    im = ax1.imshow(pmat, cmap=cmap.reversed(), vmin=0, vmax=0.2)
    for i in range(n):
        for j in range(n):
            if np.isnan(pmat[i, j]):
                ax1.text(j, i, "--", ha="center", va="center", fontsize=8, color=C.INK_MUTED)
            else:
                sig = "*" if pmat[i, j] < 0.05 else ""
                ax1.text(j, i, "%.3f%s" % (pmat[i, j], sig), ha="center", va="center",
                         fontsize=8, color="white" if pmat[i, j] < 0.07 else C.INK)
    ax1.set_title("Exact McNemar p-value (* = significant at 0.05)")
    fig.colorbar(im, ax=ax1, fraction=0.046, label="p-value (capped at 0.2)")

    im2 = ax2.imshow(jmat, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if np.isnan(jmat[i, j]):
                ax2.text(j, i, "--", ha="center", va="center", fontsize=8, color=C.INK_MUTED)
            else:
                ax2.text(j, i, "%.2f" % jmat[i, j], ha="center", va="center", fontsize=8,
                         color="white" if jmat[i, j] > 0.5 else C.INK)
    ax2.set_title("Error-set Jaccard overlap\n(low = the models fail on different images)")
    fig.colorbar(im2, ax=ax2, fraction=0.046, label="Jaccard")

    for ax in (ax1, ax2):
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels([C.display_name(k) for k in keys], rotation=30,
                           fontsize=8, ha="right")
        ax.set_yticklabels([C.display_name(k) for k in keys], fontsize=8)
        ax.grid(False)
    fig.tight_layout()
    C.save_fig(fig, "fig11_significance_and_overlap")


# =======================================================================================
# MC Dropout / triage
# =======================================================================================
def fig_uncertainty(mc, splits):
    import matplotlib.pyplot as plt
    y = np.array(splits["test"]["labels"])
    keys = [k for k in C.PLOT_ORDER if k in mc.get("models", {})]
    if not keys:
        return

    fig, axes = plt.subplots(1, len(keys), figsize=(3.5 * len(keys), 3.7), squeeze=False)
    for ax, key in zip(axes[0], keys):
        z = np.load(os.path.join(C.PROBS_DIR, "%s_mc.npz" % key))
        mean, var = z["mean_test"], z["var_test"]
        conf = np.maximum(mean, 1 - mean)
        correct = (mean >= 0.5).astype(int) == y
        ax.scatter(conf[correct], var[correct], s=5, alpha=0.30,
                   color=C.ZONE_COLORS["GREEN"], label="Correct", rasterized=True)
        ax.scatter(conf[~correct], var[~correct], s=9, alpha=0.75,
                   color=C.ZONE_COLORS["RED"], label="Incorrect", rasterized=True)
        thr = mc["models"][key]["thresholds"]
        ax.axhline(thr["tau_low"], color=C.INK, linestyle="--", linewidth=1.0)
        ax.axhline(thr["tau_high"], color=C.INK, linestyle=":", linewidth=1.0)
        ax.annotate(r"$\tau_{low}$", (0.505, thr["tau_low"]), fontsize=8, color=C.INK)
        ax.annotate(r"$\tau_{high}$", (0.505, thr["tau_high"]), fontsize=8, color=C.INK)
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.set_xlabel("MC-averaged confidence")
        if ax is axes[0][0]:
            ax.set_ylabel(r"Epistemic uncertainty $\sigma^2$")
        ax.set_title(C.display_name(key), fontsize=10)
        ax.legend(loc="upper right", fontsize=8, markerscale=2)
    fig.suptitle("Errors concentrate at high uncertainty; the dashed lines are the triage "
                 "thresholds, fitted on inner-val", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig12_uncertainty_vs_confidence")


def fig_triage(mc):
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in mc.get("models", {})]
    if not keys:
        return
    zones = ["GREEN", "YELLOW", "RED"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))

    # Panel 1: zone composition. Stacked bars rather than pies -- three slices where one is
    # ~90% makes the other two unreadable as angles.
    bottoms = np.zeros(len(keys))
    zone_handles = []
    for z in zones:
        vals = [100 * mc["models"][k]["test_zones"][z]["fraction"] for k in keys]
        b = axes[0].bar(range(len(keys)), vals, 0.6, bottom=bottoms,
                        color=C.ZONE_COLORS[z], label=z, edgecolor="white", linewidth=1.5)
        zone_handles.append(b)
        for i, (v, bt) in enumerate(zip(vals, bottoms)):
            # Only label a segment that is tall enough to hold text; the rest are called
            # out in the panel-2 axis instead of being crammed in here.
            if v > 6.0:
                axes[0].annotate("%.1f%%" % v, (i, bt + v / 2), ha="center", va="center",
                                 fontsize=8, color="white", weight="bold")
            elif v > 0:
                axes[0].annotate("%.1f%%" % v, (i + 0.34, bt + v / 2), ha="left",
                                 va="center", fontsize=7, color=C.INK)
        bottoms += np.array(vals)
    axes[0].set_ylabel("% of held-out test set")
    axes[0].set_title("Triage zone composition")
    axes[0].set_ylim(0, 108)

    # Panel 2: accuracy per zone -- the safety claim. Headroom above the bars is reserved
    # for the value labels so they never collide with the target line.
    w = 0.26
    for zi, z in enumerate(zones):
        vals = [mc["models"][k]["test_zones"][z]["accuracy"] for k in keys]
        vals = [v if v is not None else 0 for v in vals]
        bars = axes[1].bar(np.arange(len(keys)) + (zi - 1) * w, vals, w,
                           color=C.ZONE_COLORS[z], label=z)
        label_bars(axes[1], bars, vals, fmt="%.3f")
    target = mc.get("green_target_accuracy", 0.97)
    axes[1].axhline(target, color=C.INK, linestyle=":", linewidth=1.0)
    # Anchored to the axes, not to a data x-coordinate: at x = len(keys) - 0.45 the label
    # fell outside the autoscaled x-range and was clipped away.
    axes[1].annotate("GREEN target %.0f%%" % (100 * target), xy=(0.99, target),
                     xycoords=("axes fraction", "data"), xytext=(0, 5),
                     textcoords="offset points", ha="right", va="bottom",
                     fontsize=8, color=C.INK)
    axes[1].set_ylabel("Accuracy within zone")
    axes[1].set_title("Accuracy by zone (auto-reported vs referred)")
    axes[1].set_ylim(0, 1.22)

    # Panel 3: the number that justifies the protocol.
    frac = [100 * mc["models"][k]["test_zones"]["_flagged_total"]["fraction"] for k in keys]
    share = [100 * mc["models"][k]["test_zones"]["_flagged_total"]["share_of_all_errors"]
             for k in keys]
    x = np.arange(len(keys))
    top = max(share + frac)
    b1 = axes[2].bar(x - 0.19, frac, 0.38, label="% of cases sent to a human",
                     color=C.MODEL_COLORS["cnn_v1"])
    b2 = axes[2].bar(x + 0.19, share, 0.38, label="% of all errors caught",
                     color=C.ZONE_COLORS["RED"])
    label_bars(axes[2], b1, frac, fmt="%.1f")
    label_bars(axes[2], b2, share, fmt="%.1f")
    for i, k in enumerate(keys):
        e = mc["models"][k]["test_zones"]["_flagged_total"]["error_enrichment"]
        # Enrichment sits on one fixed line above every pair rather than tracking each
        # bar's height, so it cannot collide with the legend or with the value labels.
        axes[2].annotate("%.1fx" % e, (i, top * 1.22), ha="center", fontsize=9,
                         weight="bold", color=C.INK)
    axes[2].set_ylabel("Percent of the held-out test set")
    axes[2].set_title("Error enrichment in the flagged population")
    axes[2].set_ylim(0, top * 1.45)
    axes[2].legend(loc="upper left", fontsize=8)

    for ax in axes:
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([C.display_name(k) for k in keys], fontsize=8, rotation=12)

    # One figure-level legend for the zones. Repeating it inside two panels is what made
    # the earlier version collide with its own bars.
    fig.legend([h for h in zone_handles], zones, loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Three-zone clinical triage: thresholds fitted on inner-val, zones "
                 "measured on the untouched test set", fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    C.save_fig(fig, "fig13_triage_zones")


def fig_risk_coverage(mc):
    """Accuracy of the auto-reported population against how much of it is auto-reported.

    The threshold-free form of the triage argument, and the figure a reader needs in order
    to choose a review budget other than the one this paper picked. A flat line would mean
    uncertainty carries no information about error.
    """
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in mc.get("models", {})
            and "risk_coverage_test" in mc["models"][k]]
    if not keys:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for key in keys:
        rc = mc["models"][key]["risk_coverage_test"]
        cov = [r["coverage"] for r in rc]
        acc = [r["accuracy"] for r in rc]
        base = acc[-1]
        style = dict(color=C.MODEL_COLORS[key], linestyle=C.MODEL_LINESTYLES[key],
                     linewidth=2.0, label=C.display_name(key))
        ax1.plot(cov, acc, **style)
        # No per-model baseline rule here. The curve's own right-hand endpoint IS the
        # model's full-coverage accuracy, so a horizontal line at that value repeats
        # information already on the plot and does nothing but collide with the legend.

        # Panel 2, the operational read of the same curve: of all the model's errors, what
        # share ends up in front of a human, as a function of how many cases are referred.
        n = rc[-1]["n"]
        total_errors = (1.0 - base) * n
        referred_frac = [1.0 - r["coverage"] for r in rc]
        caught_share = [(total_errors - (1.0 - r["accuracy"]) * r["n"]) / total_errors
                        if total_errors > 0 else 0.0 for r in rc]
        ax2.plot(referred_frac, caught_share, **style)

    green = 1.0 - mc.get("review_budget", 0.10)
    ax1.axvline(green, color=C.INK, linestyle=":", linewidth=1.2)
    ax1.annotate("chosen GREEN coverage\n(%.0f%% auto-reported)" % (100 * green),
                 (green - 0.02, 0.955), fontsize=8, ha="right", color=C.INK)
    ax1.set_xlabel("Coverage — fraction auto-reported (most confident first)")
    ax1.set_ylabel("Accuracy within the auto-reported set")
    ax1.set_title("Risk–coverage: what withholding uncertain cases buys")
    ax1.legend(loc="lower left", fontsize=8)

    # The diagonal is the null: referring x% of cases at random catches x% of errors.
    ax2.plot([0, 1], [0, 1], color=C.INK_MUTED, linestyle=":", linewidth=1.0,
             label="random referral")
    ax2.axvline(mc.get("review_budget", 0.10), color=C.INK, linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Fraction of cases referred to a human")
    ax2.set_ylabel("Share of all model errors reaching a human")
    ax2.set_title("Errors caught per unit of review effort")
    ax2.set_xlim(0, 0.5)
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle("Held-out test set. A flat curve would mean the uncertainty signal "
                 "carries no information about error.", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig17_risk_coverage")


def fig_uncertainty_hist(mc, splits):
    import matplotlib.pyplot as plt
    y = np.array(splits["test"]["labels"])
    keys = [k for k in C.PLOT_ORDER if k in mc.get("models", {})]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.5), squeeze=False)
    for ax, key in zip(axes[0], keys):
        z = np.load(os.path.join(C.PROBS_DIR, "%s_mc.npz" % key))
        mean, var = z["mean_test"], z["var_test"]
        correct = (mean >= 0.5).astype(int) == y
        lo = max(var[var > 0].min(), 1e-9) if (var > 0).any() else 1e-9
        bins = np.logspace(np.log10(lo), np.log10(max(var.max(), lo * 10)), 45)
        ax.hist(var[correct], bins=bins, color=C.ZONE_COLORS["GREEN"], alpha=0.75,
                label="Correct", density=True)
        ax.hist(var[~correct], bins=bins, color=C.ZONE_COLORS["RED"], alpha=0.75,
                label="Incorrect", density=True)
        ax.set_xscale("log")
        ax.set_xlabel(r"$\sigma^2$ (log scale)")
        if ax is axes[0][0]:
            ax.set_ylabel("Density")
        auc = mc["models"][key]["uncertainty_vs_error"]["error_detection_auc"]
        ax.set_title("%s\nerror-detection AUC %.3f" % (C.display_name(key), auc or 0),
                     fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(r"Distribution of MC-Dropout variance, split by whether the prediction "
                 r"was right", fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig14_uncertainty_distribution")


# =======================================================================================
# XAI + TinyML summary figures
# =======================================================================================
def fig_xai_agreement(xai):
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in xai and isinstance(xai.get(k), dict)
            and "agreement_summary" in xai[k]]
    if not keys:
        return
    pairs = ["gradcam_vs_shap", "gradcam_vs_lime", "lime_vs_shap"]
    pretty = ["Grad-CAM vs SHAP", "Grad-CAM vs LIME", "LIME vs SHAP"]
    baseline = xai["_settings"]["random_iou_baseline"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
    x = np.arange(len(keys)); w = 0.26
    for pi, (pair, name) in enumerate(zip(pairs, pretty)):
        vals = [xai[k]["agreement_summary"][pair]["mean_iou"] for k in keys]
        bars = ax1.bar(x + (pi - 1) * w, vals, w, label=name,
                       color=[C.MODEL_COLORS["cnn_v1"], C.MODEL_COLORS["densenet121"],
                              C.MODEL_COLORS["resnet50"]][pi])
        label_bars(ax1, bars, vals, fmt="%.2f")
    ax1.axhline(baseline, color=C.INK, linestyle=":", linewidth=1.2)
    # Anchored in axes coordinates, not data coordinates: at x = -0.45 the label sat
    # outside the axes and was clipped away entirely.
    ax1.annotate("random-overlap baseline %.3f" % baseline, xy=(0.99, baseline),
                 xycoords=("axes fraction", "data"), xytext=(0, 3),
                 textcoords="offset points", ha="right", va="bottom",
                 fontsize=8, color=C.INK)
    ax1.set_ylabel("Mean IoU of top-%.0f%% attribution regions"
                   % (100 * xai["_settings"].get("top_pixel_fraction", 0.20)))
    ax1.set_title("Cross-method spatial agreement\n(equal-size regions; above the dotted "
                  "line beats chance)")
    ax1.set_ylim(0, max(baseline * 1.6,
                        1.35 * max([xai[k]["agreement_summary"][p]["mean_iou"] or 0
                                    for k in keys for p in pairs] + [baseline])))
    ax1.legend(fontsize=8, loc="upper left", ncol=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([C.display_name(k) for k in keys], fontsize=8, rotation=12)

    # Grad-CAM diffuseness, correct vs wrong, WITHIN each predicted class. Grouping by
    # outcome category alone cannot answer the question the paper asks: Grad-CAM explains
    # the predicted class, and evidence for "uninfected" is spread over the whole cell
    # while evidence for "parasitized" is a spot, so an uncontrolled comparison mostly
    # measures which class was predicted rather than whether it was right.
    have_ctrl = [k for k in keys if "gradcam_diffuseness_controlled" in xai[k]]
    if have_ctrl:
        groups, labels = [], []
        for cls in ("Parasitized", "Uninfected"):
            for outcome in ("mean_correct", "mean_wrong"):
                groups.append((cls, outcome))
                labels.append("pred %s\n%s" % (cls[:5], outcome.split("_")[1]))
        w2 = 0.8 / max(len(have_ctrl), 1)
        for ki, key in enumerate(have_ctrl):
            d = xai[key]["gradcam_diffuseness_controlled"]
            vals = [(d.get(cls) or {}).get(outcome) for cls, outcome in groups]
            vals = [v if v is not None else np.nan for v in vals]
            bars = ax2.bar(np.arange(len(groups)) + (ki - len(have_ctrl) / 2 + 0.5) * w2,
                           vals, w2, label=C.display_name(key), color=C.MODEL_COLORS[key])
            label_bars(ax2, bars, vals, fmt="%.2f", fontsize=6)
        ax2.set_xticks(range(len(groups)))
        ax2.set_xticklabels(labels, fontsize=7)
        ax2.set_ylabel("Normalised Grad-CAM entropy")
        ax2.set_title("Attribution diffuseness, controlled for predicted class\n"
                      "(1.0 = perfectly flat heatmap)")
        ax2.set_ylim(0, 1.18)
        ax2.legend(fontsize=8, ncol=max(len(have_ctrl), 1))
    else:
        cats = ["correct_parasitized", "correct_uninfected", "false_positive",
                "missed_infection", "high_uncertainty"]
        present = [c for c in cats
                   if any(c in xai[k]["gradcam_diffuseness_by_category"] for k in keys)]
        w2 = 0.8 / max(len(keys), 1)
        for ki, key in enumerate(keys):
            d = xai[key]["gradcam_diffuseness_by_category"]
            vals = [d.get(c, np.nan) for c in present]
            ax2.bar(np.arange(len(present)) + (ki - len(keys) / 2 + 0.5) * w2, vals, w2,
                    label=C.display_name(key), color=C.MODEL_COLORS[key])
        ax2.set_xticks(range(len(present)))
        ax2.set_xticklabels([c.replace("_", "\n") for c in present], fontsize=8)
        ax2.set_ylabel("Normalised Grad-CAM entropy")
        ax2.set_title("Attribution diffuseness by outcome\n(1.0 = perfectly flat heatmap)")
        ax2.legend(fontsize=8)
    fig.tight_layout()
    C.save_fig(fig, "fig15_xai_agreement")


def fig_tinyml(tiny):
    import matplotlib.pyplot as plt
    keys = [k for k in C.PLOT_ORDER if k in tiny.get("models", {})]
    if not keys:
        return
    variants = ["float32", "float16", "int8"]
    vcolors = {"float32": C.MODEL_COLORS["cnn_v1"],
               "float16": C.MODEL_COLORS["densenet121"],
               "int8": C.MODEL_COLORS["resnet50"]}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    x = np.arange(len(keys)); w = 0.26

    for vi, v in enumerate(variants):
        sizes = [tiny["models"][k]["variants"].get(v, {}).get("size_mb") for k in keys]
        bars = axes[0].bar(x + (vi - 1) * w, [s or 0 for s in sizes], w,
                           label=v, color=vcolors[v])
        label_bars(axes[0], bars, sizes, fmt="%.2f")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("TFLite file size (MB, log)")
    axes[0].set_title("Model footprint by precision")
    axes[0].legend(fontsize=8)

    for vi, v in enumerate(variants):
        drops = [tiny["models"][k]["variants"].get(v, {}).get(
            "accuracy_drop_points_vs_keras") for k in keys]
        bars = axes[1].bar(x + (vi - 1) * w, [d or 0 for d in drops], w,
                           label=v, color=vcolors[v])
        label_bars(axes[1], bars, drops, fmt="%+.2f")
    axes[1].axhline(0.5, color=C.INK, linestyle=":", linewidth=1.2)
    axes[1].annotate("0.5-point budget", (-0.45, 0.53), fontsize=8, color=C.INK)
    axes[1].axhline(0, color=C.INK_MUTED, linewidth=0.8)
    axes[1].set_ylabel("Accuracy drop vs Keras float32 (points)")
    axes[1].set_title("What quantization costs")
    axes[1].legend(fontsize=8)

    for vi, v in enumerate(variants):
        lat = [tiny["models"][k]["variants"].get(v, {}).get("latency", {}).get("median_ms")
               for k in keys]
        bars = axes[2].bar(x + (vi - 1) * w, [l or 0 for l in lat], w,
                           label=v, color=vcolors[v])
        label_bars(axes[2], bars, lat, fmt="%.1f")
    axes[2].set_ylabel("Latency, ms per image (batch 1)")
    axes[2].set_title("Single-image inference cost")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([C.display_name(k) for k in keys], fontsize=8, rotation=15)
    fig.suptitle("TFLite conversion: every variant scored on the full 5,510-image test set",
                 fontsize=10)
    fig.tight_layout()
    C.save_fig(fig, "fig16_tinyml")


# =======================================================================================
# Tables
# =======================================================================================
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def latex_table(headers, rows, caption, label, colspec=None):
    spec = colspec or ("l" + "r" * (len(headers) - 1))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{%s}" % caption, r"\label{tab:%s}" % label,
             r"\begin{tabular}{%s}" % spec, r"\toprule",
             " & ".join(r"\textbf{%s}" % h for h in headers) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(str(c).replace("%", r"\%") for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write_table(name, headers, rows, caption, label, colspec=None):
    C.save_table(md_table(headers, rows), "%s.md" % name)
    C.save_table(latex_table(headers, rows, caption, label, colspec), "%s.tex" % name)


def tables(ev, mc, xai, tiny, manifest):
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]

    # --- T1 architecture ---------------------------------------------------------------
    rows = []
    for k in keys:
        if k == "ensemble":
            members = " + ".join(C.display_name(m) for m in C.ENSEMBLE["members"])
            w = ev["ensemble"]["weights"] if ev.get("ensemble") else {}
            rows.append([C.display_name(k), "weighted average", "--", "--",
                         "%s (%s)" % (members,
                                      ", ".join("%.2f" % v for v in w.values())), "--"])
            continue
        m = manifest.get(k, {})
        rows.append([C.display_name(k), C.MODEL_REGISTRY[k]["label"],
                     "{:,}".format(m.get("params_total", 0)),
                     "%dx%d" % (m.get("img_size", 0), m.get("img_size", 0)),
                     m.get("preprocessing", "--"),
                     "%s %s" % (m.get("gradcam_layer", "--"),
                                "x".join(str(d) for d in (m.get("gradcam_layer_shape") or [])[1:]))])
    write_table("table1_architectures",
                ["Model", "Description", "Params", "Input", "Preprocessing",
                 "Grad-CAM target"],
                rows,
                "Architectures compared. All four networks are trained on the same "
                "72/8/20 split of the NIH malaria dataset with identical augmentation.",
                "architectures", colspec="llrlll")

    # --- T2 main results ---------------------------------------------------------------
    rows = []
    for k in keys:
        e = ev["models"][k]
        h = e["operating_points"]["headline"]["test"]
        d = e["operating_points"]["default"]["test"]
        ci = e["ci_at_headline"]["accuracy_ci95"]
        rows.append([
            C.display_name(k),
            pct(d["accuracy"]),
            pct(h["accuracy"]),
            "[%.2f, %.2f]" % (100 * ci[0], 100 * ci[1]),
            "%.4f" % h["roc_auc"],
            pct(h["sensitivity"]),
            pct(h["specificity"]),
            "%.4f" % h["f1_macro"],
            "%.4f" % e["calibration"]["ece_10bin"],
        ])
    write_table("table2_classification",
                ["Model", "Acc @0.5", "Acc @op", "95% CI", "ROC-AUC", "Sens.",
                 "Spec.", "F1", "ECE"],
                rows,
                "Classification results on the untouched held-out test set (5,510 images, "
                "2,755 per class). `@op' is each model's operating point, whose threshold "
                "was fitted on the inner-validation split only. Confidence intervals are "
                "percentile bootstrap over 2,000 resamples.",
                "classification")

    # --- T3 error breakdown ------------------------------------------------------------
    rows = []
    for k in keys:
        e = ev["models"][k]["operating_points"]
        d, h = e["default"]["test"], e["headline"]["test"]
        rows.append([C.display_name(k),
                     d["missed_infections"], d["false_alarms"], d["total_errors"],
                     h["missed_infections"], h["false_alarms"], h["total_errors"],
                     "%.3f" % h["threshold"]])
    write_table("table3_errors",
                ["Model", "Missed @0.5", "False @0.5", "Total @0.5",
                 "Missed @op", "False @op", "Total @op", "Threshold"],
                rows,
                "Error breakdown on the held-out test set. A missed infection is a "
                "parasitized cell classified as uninfected -- the clinically expensive "
                "error. Accuracy prices the two error types equally; screening does not.",
                "errors")

    # --- T4 operating points for the best model ----------------------------------------
    best = max(keys, key=lambda k:
               ev["models"][k]["operating_points"]["headline"]["test"]["accuracy"])
    rows = []
    sp = ev["models"][best]["operating_points"]
    for name, rec in [("0.5 (default)", sp["default"]),
                      ("accuracy-tuned", sp["accuracy_tuned"])] + \
                     [(k.replace("sens_", "sensitivity target "), v)
                      for k, v in sp["sensitivity_targets"].items()]:
        t = rec["test"]
        rows.append([name, "%.3f" % rec["threshold"], pct(t["accuracy"]),
                     pct(t["sensitivity"]), pct(t["specificity"]),
                     t["missed_infections"], t["false_alarms"]])
    write_table("table4_operating_points",
                ["Operating point", "Threshold", "Accuracy", "Sensitivity",
                 "Specificity", "Missed", "False alarms"],
                rows,
                "Operating points for %s. Every threshold is fitted on inner-validation "
                "and then applied unchanged to the test set." % C.display_name(best),
                "operating_points")

    # --- T5 triage ---------------------------------------------------------------------
    if mc:
        rows = []
        for k in [x for x in C.PLOT_ORDER if x in mc["models"]]:
            z = mc["models"][k]["test_zones"]
            th = mc["models"][k]["thresholds"]
            for zone in ("GREEN", "YELLOW", "RED"):
                r = z[zone]
                rows.append([C.display_name(k) if zone == "GREEN" else "",
                             zone, r["count"], pct(r["fraction"]),
                             pct(r["accuracy"]) if r["accuracy"] is not None else "--",
                             "%.2e" % r["mean_variance"] if r["mean_variance"] else "--",
                             pct(r["share_of_all_errors"], 1)])
            f = z["_flagged_total"]
            rows.append(["", "YELLOW+RED", f["count"], pct(f["fraction"]),
                         pct(f["accuracy"]) if f["accuracy"] is not None else "--",
                         "tau_lo=%.2e tau_hi=%.2e" % (th["tau_low"], th["tau_high"]),
                         "%s (%.1fx)" % (pct(f["share_of_all_errors"], 1),
                                         f["error_enrichment"])])
        write_table("table5_triage",
                    ["Model", "Zone", "Count", "% of test", "Accuracy",
                     "Mean sigma^2", "Share of errors"],
                    rows,
                    "MC-Dropout triage zones on the held-out test set (T=50 stochastic "
                    "passes). Both thresholds were calibrated on the inner-validation "
                    "split, so the zone accuracies carry no selection bias.",
                    "triage", colspec="llrrrrr")

    # --- T6 XAI ------------------------------------------------------------------------
    if xai:
        xkeys = [k for k in C.PLOT_ORDER if isinstance(xai.get(k), dict)
                 and "agreement_summary" in xai[k]]
        rows = []
        for k in xkeys:
            a = xai[k]["agreement_summary"]
            rows.append([C.display_name(k),
                         "x".join(str(d) for d in xai[k]["gradcam_map_shape"]),
                         "%.3f" % a["gradcam_vs_shap"]["mean_iou"],
                         "%.3f" % a["gradcam_vs_lime"]["mean_iou"],
                         "%.3f" % a["lime_vs_shap"]["mean_iou"],
                         "%.3f" % a["gradcam_vs_shap"]["mean_pixel_correlation"]])
        rows_d = []
        for k in xkeys:
            ctrl = xai[k].get("gradcam_diffuseness_controlled", {})
            for cls in ("Parasitized", "Uninfected"):
                cell = ctrl.get(cls)
                if not cell or cell.get("mean_wrong") is None:
                    continue
                rows_d.append([
                    C.display_name(k) if cls == "Parasitized" else "", cls,
                    "%.3f (n=%d)" % (cell["mean_correct"], cell["n_correct"]),
                    "%.3f (n=%d)" % (cell["mean_wrong"], cell["n_wrong"]),
                    "%.4f" % cell["mannwhitney_p"] if "mannwhitney_p" in cell else "--",
                    cell.get("direction", "--")])
        if rows_d:
            write_table("table9_gradcam_diffuseness",
                        ["Model", "Predicted class", "Correct", "Wrong", "p", "Direction"],
                        rows_d,
                        "Grad-CAM attribution diffuseness (normalised entropy; 1.0 is a "
                        "perfectly flat heatmap), comparing correct against incorrect "
                        "predictions WITHIN each predicted class. The control matters: "
                        "Grad-CAM explains the predicted class, and evidence for "
                        "`uninfected' is spread across the whole cell while evidence for "
                        "`parasitized' is localised, so an uncontrolled comparison "
                        "measures which class was predicted rather than whether the "
                        "prediction was correct. p is a two-sided Mann-Whitney U test.",
                        "diffuseness", colspec="llrrrl")

        write_table("table6_xai_agreement",
                    ["Model", "Grad-CAM map", "GC-SHAP IoU", "GC-LIME IoU",
                     "LIME-SHAP IoU", "GC-SHAP pixel r"],
                    rows,
                    "Cross-method attribution agreement, measured as the intersection "
                    "over union of each method's evidence region, defined as its "
                    "highest-attribution %.0f\\%% of pixels. Equal-size regions are what "
                    "makes the null well defined: two independent regions of that size "
                    "overlap with expected IoU %.3f, so that is the value each entry "
                    "should be read against. All three methods explain the model's "
                    "predicted class."
                    % (100 * xai["_settings"].get("top_pixel_fraction", 0.20),
                       xai["_settings"]["random_iou_baseline"]),
                    "xai_agreement")

    # --- T7 TinyML ---------------------------------------------------------------------
    if tiny:
        rows = []
        for k in [x for x in C.PLOT_ORDER if x in tiny["models"]]:
            e = tiny["models"][k]
            for v in ("float32", "float16", "int8"):
                r = e["variants"].get(v)
                if not r:
                    continue
                if "error" in r:
                    rows.append([C.display_name(k) if v == "float32" else "", v,
                                 "conversion failed", "--", "--", "--", "--"])
                    continue
                rows.append([C.display_name(k) if v == "float32" else "", v,
                             "%.3f" % r["size_mb"],
                             "%.1fx" % (r["compression_vs_tflite_float32"] or 1),
                             pct(r["accuracy"]),
                             "%+.2f" % (-r["accuracy_drop_points_vs_keras"]),
                             "%.2f" % r["latency"]["median_ms"]])
        write_table("table7_tinyml",
                    ["Model", "Precision", "Size (MB)", "Compression", "Accuracy",
                     "Delta pts", "ms/img"],
                    rows,
                    "Post-training quantization. Every variant is scored on the full "
                    "5,510-image held-out test set; the int8 calibration set is drawn "
                    "from the training split only. Latency is batch-1 CPU inference.",
                    "tinyml", colspec="llrrrrr")

    # --- T8 significance ---------------------------------------------------------------
    rows = []
    for name, r in ev["mcnemar"].items():
        a, b = name.split("_vs_")
        ov = ev["error_overlap"].get(name, {})
        rows.append([C.display_name(a), C.display_name(b),
                     r["a_wins"], r["b_wins"], "%.4f" % r["p_value"],
                     "yes" if r["significant_at_05"] else "no",
                     "%.2f" % ov.get("jaccard", float("nan"))])
    write_table("table8_significance",
                ["Model A", "Model B", "A wins", "B wins", "p", "Significant",
                 "Error Jaccard"],
                rows,
                "Exact McNemar tests over discordant test-set predictions at the 0.5 "
                "cutoff, with the Jaccard overlap of the two models' error sets. Low "
                "overlap is what makes ensembling worthwhile.",
                "significance", colspec="llrrrll")


# =======================================================================================
def main():
    C.apply_style()
    C.banner("Step 6 -- figures and tables")

    splits = C.load_splits()
    ev = C.load_json("evaluation.json") if have("evaluation.json") else None
    mc = C.load_json("mc_dropout.json") if have("mc_dropout.json") else None
    xai = C.load_json("xai.json") if have("xai.json") else None
    tiny = C.load_json("tinyml.json") if have("tinyml.json") else None
    manifest = C.load_json("model_manifest.json") if have("model_manifest.json") else {}

    print("[info] inputs: evaluation=%s mc_dropout=%s xai=%s tinyml=%s"
          % (bool(ev), bool(mc), bool(xai), bool(tiny)))

    fig_dataset(splits)
    fig_samples(splits)
    fig_training_curves()

    if ev:
        fig_roc_pr(ev, splits)
        fig_confusion(ev)
        fig_accuracy_ci(ev)
        fig_error_breakdown(ev)
        fig_threshold_sweep(ev, splits)
        fig_calibration(ev)
        fig_significance(ev)
        fig_cost_benefit(ev, tiny)
    if mc:
        fig_uncertainty(mc, splits)
        fig_triage(mc)
        fig_uncertainty_hist(mc, splits)
        fig_risk_coverage(mc)
    if xai:
        fig_xai_agreement(xai)
    if tiny:
        fig_tinyml(tiny)
    if ev:
        tables(ev, mc, xai, tiny, manifest)

    figs = sorted(f for f in os.listdir(C.FIGURES_DIR) if f.endswith(".png"))
    tabs = sorted(f for f in os.listdir(C.TABLES_DIR) if f.endswith(".md"))
    print("\n[done] %d figures, %d tables" % (len(figs), len(tabs)))
    for f in figs:
        print("       figures/%s" % f)
    for t in tabs:
        print("       tables/%s (+ .tex)" % t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
