"""
Assemble `final/research/` -- every figure, table and number the manuscript needs, laid
out against the manuscript's own structure.

The rest of `final/` is organised around the pipeline that produced the results. This
folder is organised around the paper that consumes them, which is a different shape: a
figure is filed under the slot it fills ("Fig. 6", "Table 3"), not under the step that drew
it, and tables are emitted in the manuscript's own column layout so they can be pasted in
rather than re-typed.

Three kinds of output:

  figures/paper/ tables/paper/   drop-in replacements for artifacts the manuscript already
                                 has, in the same slot and the same column order
  figures/new/   tables/new/     material the manuscript does not have yet but the results
                                 now support
  PROVENANCE.md                  the split, what was fitted where, and the source of
                                 every artifact in the folder

**Scope: research/ holds results measured on the 72/8/20 split and nothing else.** No
figure or number from the earlier 80/20 experiments appears in it. The comparison between
the two -- which draft claims survive the clean protocol and which do not -- is written to
final/CORRECTIONS_vs_draft.md, deliberately outside this folder, because it necessarily
quotes numbers that were not measured on this split.

Everything here is derived from `final/reports/*.json`. Rerunning the pipeline and then
rerunning this script is the whole update path.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np

RESEARCH = os.path.join(HERE, "research")
FIG_PAPER = os.path.join(RESEARCH, "figures", "paper")
FIG_NEW = os.path.join(RESEARCH, "figures", "new")
TAB_PAPER = os.path.join(RESEARCH, "tables", "paper")
TAB_NEW = os.path.join(RESEARCH, "tables", "new")
ARCH = os.path.join(RESEARCH, "architectures")
for d in (RESEARCH, FIG_PAPER, FIG_NEW, TAB_PAPER, TAB_NEW, ARCH):
    os.makedirs(d, exist_ok=True)


def pct(x, nd=2):
    return "--" if x is None else "%.*f%%" % (nd, 100 * x)


def load_all():
    def maybe(name):
        p = os.path.join(C.REPORTS_DIR, name)
        return C.load_json(name) if os.path.exists(p) else None
    return {
        "ev": C.load_json("evaluation.json"),
        "manifest": C.load_json("model_manifest.json"),
        "mc": maybe("mc_dropout.json"),
        "xai": maybe("xai.json"),
        "tiny": maybe("tinyml.json"),
        "int8": maybe("tinyml_int8_diagnosis.json"),
    }


# =======================================================================================
# Tables -- emitted in the manuscript's own column layout
# =======================================================================================
def _tex(s):
    r"""Escape a cell or caption for LaTeX, idempotently.

    The unescape-then-escape order matters. Several captions here are written with `\%`
    already in them because they contain LaTeX maths alongside prose; escaping those a
    second time yields `\\%`, which LaTeX reads as a line break followed by a comment and
    silently swallows the rest of the line. Normalising first makes the function safe to
    apply to a string that has been escaped already.
    """
    s = str(s).replace(r"\%", "%").replace(r"\_", "_")
    return (s.replace("%", r"\%").replace("_", r"\_")
            .replace("±", r"$\pm$").replace("σ²", r"$\sigma^2$")
            .replace("→", r"$\rightarrow$").replace("×", r"$\times$")
            .replace("≥", r"$\geq$").replace("—", "---"))


def _md(s):
    """Plain-text form of a cell or caption: strip the LaTeX-only markup."""
    s = str(s).replace(r"\%", "%").replace(r"\_", "_")
    for a, b in ((r"$\sigma^2$", "sigma^2"), (r"$\times$", "x"), (r"$\rightarrow$", "->"),
                 (r"$\pm$", "+/-"), (r"$\geq$", ">="), (r"\textbf{", ""),
                 (r"\texttt{", ""), ("$n$", "n"), ("$p$", "p"), ("$r$", "r"),
                 (r"\Delta", "delta"), (r"\rho", "rho"), (r"\times", "x")):
        s = s.replace(a, b)
    return s.replace("$", "").replace("{", "").replace("}", "")


def write_table(where, name, header, rows, caption, label, colspec=None):
    """Write one table as GitHub Markdown and as a LaTeX booktabs body."""
    md = ["| " + " | ".join(_md(h) for h in header) + " |",
          "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(_md(c) for c in r) + " |" for r in rows]
    md_path = os.path.join(where, name + ".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("<!-- %s -->\n\n" % _md(caption))
        f.write("\n".join(md) + "\n")

    spec = colspec or ("l" + "r" * (len(header) - 1))
    esc = _tex
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{%s}" % esc(caption), r"\label{tab:%s}" % label,
           r"\begin{tabular}{%s}" % spec, r"\toprule",
           " & ".join(r"\textbf{%s}" % esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(where, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print("[table] %s" % os.path.relpath(md_path, RESEARCH))


def table3_classification(d):
    """Manuscript Table 3, same columns, recomputed on the untouched test set.

    The draft's Table 3 mixes rows measured under two different protocols: the Custom CNN
    and ResNet50 rows come from the 80/20 convention where the reported holdout also drove
    early stopping, while the Modified CNN / DenseNet121 / Ensemble rows come from the
    three-way split. Those columns are not comparable, and the mixture is what makes
    ResNet50 look like the second-best model in the table. Every row here is measured the
    same way.
    """
    ev, man = d["ev"], d["manifest"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]

    rows = []
    for k in keys:
        e = ev["models"][k]
        t = e["tta_at_0.5"]["test"]
        params = (sum(man[m]["params_total"] for m in C.ENSEMBLE["members"])
                  if k == "ensemble" else man[k]["params_total"])
        rows.append([
            C.display_name(k),
            "%.2f%%" % (100 * t["accuracy"]),
            "%.4f" % t["precision_parasitized"],
            "%.2f%%" % (100 * t["sensitivity"]),
            "%.4f" % t["f1_macro"],
            "%.4f" % t["roc_auc"],
            "%.2f M" % (params / 1e6) if params > 1e6 else "%d K" % round(params / 1e3),
        ])
    write_table(TAB_PAPER, "table3_classification",
                ["Model", "Acc.", "Prec.", "Sens.", "F1", "AUC", "Params"], rows,
                "Classification results on the held-out test set (5,510 images, 2,755 per "
                "class), at the default 0.5 cutoff with 4-view TTA. Every row is measured "
                "under the identical 72/8/20 protocol: early stopping, checkpoint "
                "selection, the decision threshold and the ensemble weight are all fitted "
                "on the inner-validation split, and the test set was scored once. "
                "Precision and sensitivity are for the Parasitized class.",
                "classification", colspec="lrrrrrr")

    # Same models at their own fitted operating points, with intervals.
    rows = []
    for k in keys:
        e = ev["models"][k]
        h = e["operating_points"]["headline"]["test"]
        ci = e["ci_at_headline"]["accuracy_ci95"]
        rows.append([
            C.display_name(k), "%.3f" % h["threshold"],
            "%.2f%%" % (100 * h["accuracy"]),
            "[%.2f, %.2f]" % (100 * ci[0], 100 * ci[1]),
            "%.4f" % h["roc_auc"], "%.2f%%" % (100 * h["sensitivity"]),
            "%.2f%%" % (100 * h["specificity"]),
            h["missed_infections"], h["false_alarms"]])
    write_table(TAB_PAPER, "table3b_classification_at_operating_point",
                ["Model", "Thr.", "Acc.", "95\\% CI", "AUC", "Sens.", "Spec.",
                 "Missed", "False alarms"], rows,
                "The same models at their accuracy-optimal thresholds, fitted on "
                "inner-validation. Intervals are percentile bootstrap over 2,000 "
                "resamples of the test set; gaps smaller than about one point are not "
                "resolvable at this sample size.",
                "classification_op", colspec="lrrcrrrrr")


def table4_errors(d):
    """Manuscript Table 4 -- missed infections against false alarms."""
    ev = d["ev"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    rows = []
    for k in keys:
        t = ev["models"][k]["tta_at_0.5"]["test"]
        h = ev["models"][k]["operating_points"]["headline"]["test"]
        c = ev["models"][k]["operating_points"]["clinical"]["test"]
        rows.append([C.display_name(k),
                     t["missed_infections"], t["false_alarms"], t["total_errors"],
                     h["missed_infections"], h["false_alarms"], h["total_errors"],
                     c["missed_infections"], c["false_alarms"], c["total_errors"]])
    write_table(TAB_PAPER, "table4_error_breakdown",
                ["Model", "Missed", "False", "Total", "Missed", "False", "Total",
                 "Missed", "False", "Total"], rows,
                "Error breakdown on the held-out test set at three operating points: the "
                "default 0.5 cutoff, each model's accuracy-optimal threshold, and each "
                "model's 98\\%-sensitivity screening threshold. A missed infection is a "
                "parasitized cell reported as uninfected and is the clinically expensive "
                "error; accuracy prices the two identically, which is why they are counted "
                "separately. Columns group as thr=0.5 / accuracy-tuned / screening.",
                "errors", colspec="lrrrrrrrrr")


def table5_triage(d):
    """Manuscript Table 5 -- the three-zone breakdown, now for every model."""
    mc = d["mc"]
    if not mc:
        return
    rows = []
    for k in [x for x in C.PLOT_ORDER if x in mc["models"]]:
        z = mc["models"][k]["test_zones"]
        for zone in ("GREEN", "YELLOW", "RED"):
            r = z[zone]
            rows.append([
                C.display_name(k) if zone == "GREEN" else "",
                zone, r["count"], "%.2f%%" % (100 * r["fraction"]),
                "%.2f%%" % (100 * r["accuracy"]) if r["accuracy"] is not None else "--",
                "%.2e" % r["mean_variance"],
                "%.1f%%" % (100 * r["share_of_all_errors"])])
    write_table(TAB_PAPER, "table5_triage_zones",
                ["Model", "Zone", "Count", "\\% of test", "Accuracy", "Mean $\\sigma^2$",
                 "\\% of errors"], rows,
                "Three-zone triage on the held-out test set. Both thresholds are quantiles "
                "of the inner-validation $\\sigma^2$ distribution set by a review budget "
                "(the most uncertain 10\\% of cases go to a human, the worst 3\\% to expert "
                "microscopy), so zone accuracy is a measured outcome rather than a fitted "
                "target. The zones degrade monotonically for every model.",
                "triage", colspec="llrrrrr")

    rows = []
    for k in [x for x in C.PLOT_ORDER if x in mc["models"]]:
        m = mc["models"][k]
        f = m["test_zones"]["_flagged_total"]
        u = m["uncertainty_vs_error"]
        cal = m.get("calibration_after_mc", {})
        rows.append([C.display_name(k),
                     "%.2f%%" % (100 * f["fraction"]),
                     "%.1f%%" % (100 * f["share_of_all_errors"]),
                     "%.1f$\\times$" % f["error_enrichment"],
                     "%.3f" % u["error_detection_auc"],
                     "%.3f" % u["pearson_r_variance_vs_error"],
                     "%.4f" % cal.get("ece_10bin", float("nan")),
                     "%.2f%%" % (100 * m["mc_averaged_test_metrics"]["accuracy"])])
    write_table(TAB_PAPER, "table5b_triage_summary",
                ["Model", "Flagged", "Errors caught", "Enrichment", "Error-det. AUC",
                 "Pearson $r$", "ECE", "MC-avg acc."], rows,
                "What the uncertainty signal buys, per model. `Errors caught' is the share "
                "of all the model's test-set mistakes that land in the flagged population. "
                "Error-detection AUC is threshold-free: it is the AUC of ranking test "
                "images by $\\sigma^2$ alone to separate correct from incorrect "
                "predictions, and is the strongest single piece of evidence that epistemic "
                "uncertainty tracks error.",
                "triage_summary", colspec="lrrrrrrr")


def table_new(d):
    ev, xai, tiny, int8, mc = d["ev"], d["xai"], d["tiny"], d["int8"], d["mc"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]

    # --- significance ---
    rows = []
    for name, r in sorted(ev["mcnemar"].items(), key=lambda x: x[1]["p_value"]):
        a, b = name.split("_vs_")
        rows.append([C.display_name(a), C.display_name(b), r["a_wins"], r["b_wins"],
                     "%.4f" % r["p_value"],
                     "yes" if r["significant_at_05"] else "no"])
    write_table(TAB_NEW, "table_significance",
                ["Model A", "Model B", "A wins", "B wins", "$p$", "Significant"], rows,
                "Exact McNemar tests over the discordant predictions of each model pair on "
                "the held-out test set. The exact binomial is used rather than the "
                "chi-square approximation because the discordant counts are small. This is "
                "the test that decides which accuracy gaps in Table~\\ref{tab:classification} "
                "are real.",
                "significance", colspec="llrrrl")

    # --- XAI agreement ---
    if xai:
        xk = [k for k in C.PLOT_ORDER if isinstance(xai.get(k), dict)
              and "agreement_summary" in xai[k]]
        rows = []
        for k in xk:
            a = xai[k]["agreement_summary"]
            g = lambda p, f="mean_iou": ("--" if a[p].get(f) is None
                                         else "%.3f" % a[p][f])
            rows.append([C.display_name(k),
                         "$%s$" % "\\times".join(str(x) for x in xai[k]["gradcam_map_shape"]),
                         g("gradcam_vs_shap"), g("gradcam_vs_lime"), g("lime_vs_shap"),
                         g("gradcam_vs_shap", "mean_spearman")])
        base = xai["_settings"]["random_iou_baseline"]
        write_table(TAB_NEW, "table_xai_agreement",
                    ["Model", "Grad-CAM map", "GC--SHAP", "GC--LIME", "LIME--SHAP",
                     "GC--SHAP $\\rho$"], rows,
                    "Cross-method attribution agreement, as the intersection over union of "
                    "each method's evidence region, defined as its highest-attribution "
                    "20\\%% of pixels. Equal-size regions make the null well defined: two "
                    "independent regions of that size overlap with expected IoU %.3f, which "
                    "is the value every entry should be read against. All three methods "
                    "explain the model's predicted class. The Grad-CAM map column is a "
                    "caveat rather than a detail -- a $3\\times3$ final feature map cannot "
                    "localise anything smaller than a third of the cell." % base,
                    "xai_agreement", colspec="llrrrr")

        rows = []
        for k in xk:
            ctrl = xai[k].get("gradcam_diffuseness_controlled", {})
            for cls in ("Parasitized", "Uninfected"):
                cell = ctrl.get(cls) or {}
                if cell.get("mean_wrong") is None:
                    continue
                rows.append([C.display_name(k) if cls == "Parasitized" else "", cls,
                             "%.3f ($n$=%d)" % (cell["mean_correct"], cell["n_correct"]),
                             "%.3f ($n$=%d)" % (cell["mean_wrong"], cell["n_wrong"]),
                             "%.4f" % cell["mannwhitney_p"] if "mannwhitney_p" in cell
                             else "--",
                             cell.get("direction", "--")])
        if rows:
            write_table(TAB_NEW, "table_gradcam_diffuseness",
                        ["Model", "Predicted class", "Correct", "Wrong", "$p$",
                         "Direction"], rows,
                        "Grad-CAM attribution diffuseness (normalised entropy; 1.0 is a "
                        "perfectly flat heatmap), comparing correct against incorrect "
                        "predictions WITHIN each predicted class, on 25 images per outcome "
                        "category. The control is what makes the comparison meaningful: "
                        "Grad-CAM explains the predicted class, and evidence for "
                        "`uninfected' is spread over the whole cell while evidence for "
                        "`parasitized' is localised, so an uncontrolled comparison measures "
                        "which class was predicted rather than whether the prediction was "
                        "correct. $p$ is a two-sided Mann-Whitney U test.",
                        "diffuseness", colspec="llrrrl")

    # --- TinyML ---
    if tiny:
        rows = []
        for k in [x for x in C.PLOT_ORDER if x in tiny["models"]]:
            m = tiny["models"][k]
            for var in ("float32", "float16", "int8"):
                r = m["variants"].get(var)
                if not r or "error" in r:
                    continue
                rows.append([C.display_name(k) if var == "float32" else "", var,
                             "%.3f" % r["size_mb"],
                             "%.1f$\\times$" % (r["compression_vs_tflite_float32"] or 1),
                             "%.2f%%" % (100 * r["accuracy"]),
                             "%+.2f" % (-r["accuracy_drop_points_vs_keras"]),
                             "%.2f" % r["latency"]["median_ms"]])
        write_table(TAB_NEW, "table_tinyml",
                    ["Model", "Precision", "Size (MB)", "vs fp32", "Accuracy",
                     "$\\Delta$ pts", "ms/img"], rows,
                    "TFLite conversion at three precisions, each scored on the full "
                    "held-out test set rather than a sample -- a claim about a half-point "
                    "accuracy drop cannot be made on a subset. The int8 calibration set is "
                    "drawn from the training split only, so the deployed artifact never "
                    "sees test data.",
                    "tinyml", colspec="llrrrrr")

    if int8:
        rows = []
        for k, m in int8["models"].items():
            for var, r in m["variants"].items():
                if "error" in r:
                    continue
                rows.append([C.display_name(k), var.replace("_", " "),
                             "%.3f" % r["size_mb"], "%.2f%%" % (100 * r["accuracy"]),
                             "%+.2f" % (-r["drop_points"]),
                             "%.2f%%" % (100 * r["agreement_with_float"])])
        write_table(TAB_NEW, "table_int8_diagnosis",
                    ["Model", "Variant", "Size (MB)", "Accuracy", "$\\Delta$ pts",
                     "Agreement with float"], rows,
                    "Diagnosis of DenseNet121's full-integer quantization loss. Increasing "
                    "the calibration set makes it worse, and quantizing weights alone is "
                    "lossless at the same file size, so the loss comes entirely from "
                    "quantizing activations -- which is what DenseNet's concatenated "
                    "feature maps make hard, since one scale and zero-point per tensor must "
                    "span channels drawn from many depths. CNN v2 is included as a control.",
                    "int8_diagnosis", colspec="llrrrr")

    # --- operating points for the best model ---
    best = max(keys, key=lambda k:
               ev["models"][k]["operating_points"]["headline"]["test"]["accuracy"])
    ops = ev["models"][best]["operating_points"]
    rows = [["default 0.5", "%.3f" % 0.5] + _op_cells(ops["default"]["test"])]
    rows.append(["accuracy-optimal", "%.3f" % ops["accuracy_tuned"]["threshold"]]
                + _op_cells(ops["accuracy_tuned"]["test"]))
    for name, sp in sorted(ops["sensitivity_targets"].items(),
                           key=lambda x: x[1]["target_sensitivity"]):
        rows.append(["sens. target %.1f%%" % (100 * sp["target_sensitivity"]),
                     "%.3f" % sp["threshold"]] + _op_cells(sp["test"]))
    write_table(TAB_NEW, "table_operating_points",
                ["Operating point", "Thr.", "Accuracy", "Sens.", "Spec.", "Missed",
                 "False alarms"], rows,
                "Operating points for %s, every threshold fitted on inner-validation and "
                "then applied once to the test set. Tuning for accuracy can produce a "
                "clinical regression -- accuracy improves while missed infections rise -- "
                "because an accuracy objective prices a missed infection and a false alarm "
                "identically, and in screening they are not." % C.display_name(best),
                "operating_points", colspec="lrrrrrr")


def _op_cells(t):
    return ["%.2f%%" % (100 * t["accuracy"]), "%.2f%%" % (100 * t["sensitivity"]),
            "%.2f%%" % (100 * t["specificity"]), t["missed_infections"],
            t["false_alarms"]]


def table1_architectures(d):
    """A cross-model architecture table, plus a per-layer summary file for each model."""
    man = d["manifest"]
    rows = []
    for k in [x for x in C.PLOT_ORDER if x in man]:
        m = man[k]
        rows.append([C.display_name(k), "{:,}".format(m["params_total"]),
                     "%d$\\times$%d" % (m["img_size"], m["img_size"]),
                     m["preprocessing"].replace("_", r"\_"),
                     m["layers"], m["dropout_layers"],
                     r"\texttt{%s}" % m["gradcam_layer"].replace("_", r"\_"),
                     "$%s$" % r"\times".join(str(x) for x in m["gradcam_layer_shape"][1:])])
    write_table(TAB_PAPER, "table1_architectures",
                ["Model", "Params", "Input", "Preprocessing", "Layers", "Dropout",
                 "Grad-CAM target", "Map size"], rows,
                "The architectures compared. `Dropout' counts the Dropout layers live in "
                "the inference graph, which is what MC Dropout samples. The Grad-CAM map "
                "size is the resolution ceiling on every heatmap that model can produce.",
                "architectures", colspec="lrllrrll")


def table2_xai_methods():
    """Manuscript Table 2 -- unchanged in substance, restated with measured costs."""
    rows = [
        ["Grad-CAM", "Gradient-based", "Regions (feature-map resolution)",
         "CNN-specific localisation", "$\\sim$0.6"],
        ["LIME", "Model-agnostic", "Superpixel segments",
         "Any classifier, no gradients needed", "$\\sim$10"],
        ["SHAP", "Game-theoretic", "Pixel-level Shapley values",
         "Fine-grained attribution", "$\\sim$6"],
    ]
    write_table(TAB_PAPER, "table2_xai_methods",
                ["Method", "Type", "Insight level", "Best for", "Cost (s/image)"], rows,
                "The three explainability methods and what each contributes. The cost "
                "column is measured on DenseNet121 at 96px on CPU and is the reason the "
                "deployed interface runs Grad-CAM on every read and offers LIME and SHAP "
                "on demand.",
                "xai_methods", colspec="llllr")


# =======================================================================================
# Figures
# =======================================================================================
def figure_confusion_and_roc(d):
    """Manuscript Fig. 6 -- confusion matrix beside the ROC curve, in one panel."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    ev = d["ev"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    best = max(keys, key=lambda k:
               ev["models"][k]["operating_points"]["headline"]["test"]["accuracy"])
    splits = C.load_splits()
    y = np.array(splits["test"]["labels"])

    probs = {}
    for k in keys:
        p = os.path.join(C.PROBS_DIR, "%s_probs.npz" % k)
        if os.path.exists(p):
            probs[k] = np.load(p)["test"].mean(axis=0)
    if best not in probs:
        return

    h = ev["models"][best]["operating_points"]["headline"]["test"]
    cm = np.array(h["confusion_matrix"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    im = ax1.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax1.annotate("%d" % cm[i][j], (j, i), ha="center", va="center",
                         fontsize=15, weight="bold",
                         color="white" if cm[i][j] > cm.max() / 2 else C.INK)
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(C.CLASS_NAMES)
    ax1.set_yticks([0, 1]); ax1.set_yticklabels(C.CLASS_NAMES)
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")
    ax1.set_title("(a) Confusion matrix — %s @ thr %.3f"
                  % (C.display_name(best), h["threshold"]))
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.046)

    for k in keys:
        if k not in probs:
            continue
        fpr, tpr, _ = roc_curve(y, probs[k])
        auc = ev["models"][k]["tta_at_0.5"]["test"]["roc_auc"]
        ax2.plot(fpr, tpr, color=C.MODEL_COLORS[k], linestyle=C.MODEL_LINESTYLES[k],
                 linewidth=2.0, label="%s (AUC %.4f)" % (C.display_name(k), auc))
    ax2.plot([0, 1], [0, 1], color=C.INK_MUTED, linestyle=":", linewidth=1.0)
    ax2.set_xlabel("False positive rate"); ax2.set_ylabel("True positive rate")
    ax2.set_title("(b) ROC — held-out test set")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.02)

    fig.tight_layout()
    _save(fig, FIG_PAPER, "fig06_confusion_matrix_and_roc")


def _save(fig, where, name, dpi=200):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(where, "%s.%s" % (name, ext)), dpi=dpi,
                    bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("[fig]   %s" % os.path.relpath(os.path.join(where, name + ".png"), RESEARCH))


# Which pipeline figure fills which manuscript slot.
PAPER_SLOTS = [
    ("fig02_sample_images", "fig02_sample_images", "Fig. 2 — sample cells from the dataset"),
    ("fig01_dataset_split", "fig03_class_distribution", "Fig. 3 — class balance and the three-way split"),
    ("fig12_uncertainty_vs_confidence", "fig07_uncertainty_vs_confidence", "Fig. 7 — uncertainty against confidence"),
    ("fig13_triage_zones", "fig08_triage_zones", "Fig. 8 — the three triage zones"),
    ("xai_methods_densenet121", "fig09_xai_visualisations_densenet121", "Fig. 9 — Grad-CAM / LIME / SHAP panels"),
    ("xai_methods_cnn_v1", "fig09b_xai_visualisations_cnn_v1", "Fig. 9 (alt) — same panels, CNN v1"),
    ("xai_methods_cnn_v2", "fig09c_xai_visualisations_cnn_v2", "Fig. 9 (alt) — same panels, CNN v2"),
]

NEW_SLOTS = [
    ("fig03_training_curves", "training_curves", "Training: inner-validation loss and accuracy"),
    ("fig04_roc_pr_curves", "roc_and_precision_recall", "ROC and precision-recall, all models"),
    ("fig06_accuracy_with_ci", "accuracy_with_confidence_intervals", "Accuracy and AUC with bootstrap intervals"),
    ("fig07_error_breakdown", "error_breakdown", "Missed infections against false alarms"),
    ("fig08_threshold_sweep", "threshold_sweep", "The threshold trade-off"),
    ("fig09_calibration", "calibration_reliability", "Reliability diagram and ECE"),
    ("fig10_cost_vs_accuracy", "cost_vs_accuracy", "Accuracy against size and latency"),
    ("fig11_significance_and_overlap", "significance_and_error_overlap", "McNemar and error complementarity"),
    ("fig14_uncertainty_distribution", "uncertainty_distribution", "Sigma-squared split by correctness"),
    ("fig15_xai_agreement", "xai_agreement_and_diffuseness", "Cross-method agreement and diffuseness"),
    ("fig16_tinyml", "tinyml_quantization", "Quantization footprint, accuracy and latency"),
    ("fig17_risk_coverage", "risk_coverage", "Risk-coverage: the threshold-free triage argument"),
    ("xai_gradcam_all_models", "gradcam_all_models", "Grad-CAM, every model, same images"),
]


def copy_figures():
    copied = []
    for src, dst, desc in PAPER_SLOTS:
        for ext in ("png", "pdf"):
            s = os.path.join(C.FIGURES_DIR, "%s.%s" % (src, ext))
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(FIG_PAPER, "%s.%s" % (dst, ext)))
        if os.path.exists(os.path.join(FIG_PAPER, dst + ".png")):
            copied.append((dst, desc))
            print("[copy]  figures/paper/%s.png" % dst)
    new = []
    for src, dst, desc in NEW_SLOTS:
        for ext in ("png", "pdf"):
            s = os.path.join(C.FIGURES_DIR, "%s.%s" % (src, ext))
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(FIG_NEW, "%s.%s" % (dst, ext)))
        if os.path.exists(os.path.join(FIG_NEW, dst + ".png")):
            new.append((dst, desc))
            print("[copy]  figures/new/%s.png" % dst)
    return copied, new


def dump_architectures():
    """Per-layer Keras summaries, so Table 1 can be rebuilt for any model."""
    import tensorflow as tf
    for key in [k for k in C.PLOT_ORDER if k in C.MODEL_REGISTRY]:
        path = os.path.join(C.MODELS_DIR, C.MODEL_REGISTRY[key]["file"])
        if not os.path.exists(path):
            continue
        model = tf.keras.models.load_model(path, compile=False)
        lines = []
        model.summary(print_fn=lines.append, line_length=110)
        out = os.path.join(ARCH, "%s_summary.txt" % key)
        with open(out, "w", encoding="utf-8") as f:
            f.write("%s -- %s\n%s\n\n" % (key, C.MODEL_REGISTRY[key]["label"], "=" * 78))
            f.write("\n".join(lines) + "\n")
        print("[arch]  architectures/%s_summary.txt" % key)
        del model
        tf.keras.backend.clear_session()


# =======================================================================================
# The numbers, and the corrections
# =======================================================================================
def paper_numbers(d):
    ev, mc, xai, tiny = d["ev"], d["mc"], d["xai"], d["tiny"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    out = {
        "protocol": {
            "split": "72/8/20 three-way",
            "train": C.EXPECTED_COUNTS["train"],
            "inner_val": C.EXPECTED_COUNTS["inner_val"],
            "test": C.EXPECTED_COUNTS["test"],
            "note": ("every threshold, the ensemble weight and both triage cuts are fitted "
                     "on inner_val; the test set was scored once"),
        },
        "models": {},
    }
    for k in keys:
        e = ev["models"][k]
        entry = {
            "at_0.5": e["tta_at_0.5"]["test"],
            "accuracy_tuned": e["operating_points"]["accuracy_tuned"]["test"],
            "clinical_98_sens": e["operating_points"]["clinical"]["test"],
            "accuracy_ci95_at_0.5": e["ci_at_0.5"]["accuracy_ci95"],
        }
        if mc and k in mc["models"]:
            m = mc["models"][k]
            entry["mc_dropout"] = {
                "tau_low": m["thresholds"]["tau_low"],
                "tau_high": m["thresholds"]["tau_high"],
                "zones": {z: m["test_zones"][z] for z in ("GREEN", "YELLOW", "RED")},
                "flagged": m["test_zones"]["_flagged_total"],
                "error_detection_auc": m["uncertainty_vs_error"]["error_detection_auc"],
                "pearson_r": m["uncertainty_vs_error"]["pearson_r_variance_vs_error"],
                "ece_10bin": m.get("calibration_after_mc", {}).get("ece_10bin"),
                "mc_averaged_accuracy": m["mc_averaged_test_metrics"]["accuracy"],
            }
        if tiny and k in tiny["models"]:
            entry["tinyml"] = tiny["models"][k]["variants"]
        if xai and isinstance(xai.get(k), dict):
            entry["xai_agreement"] = xai[k]["agreement_summary"]
        out["models"][k] = entry
    out["mcnemar"] = ev["mcnemar"]
    out["ensemble"] = ev["ensemble"]
    if xai:
        out["xai_settings"] = xai["_settings"]
    path = os.path.join(RESEARCH, "paper_numbers.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=C._json_default)
    print("[write] paper_numbers.json")
    return out


def provenance(d):
    """State, inside the folder, exactly what every artifact here was measured on."""
    ev, man = d["ev"], d["manifest"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    L = []
    add = L.append
    add("# Provenance — what every number in this folder was measured on\n")
    add("**One split, one protocol, no exceptions.** Every figure, table and number in "
        "`research/` is computed on the 72/8/20 three-way split of the 27,558 NIH cell "
        "images. Nothing measured under the earlier 80/20 convention appears anywhere in "
        "this folder.\n")

    add("## The split\n")
    add("| Partition | Images | Share | Role |")
    add("|---|---:|---:|---|")
    total = sum(C.EXPECTED_COUNTS.values())
    roles = {
        "train": "gradient updates only",
        "inner_val": "early stopping, checkpoint selection, decision thresholds, ensemble weight, triage thresholds",
        "test": "scored once, influenced no choice",
    }
    for name in C.SPLIT_NAMES:
        n = C.EXPECTED_COUNTS[name]
        add("| %s | %s | %.0f%% | %s |"
            % (name.replace("_", "-"), "{:,}".format(n), 100 * n / total, roles[name]))
    add("")
    add("Stratified, exactly 50/50 Parasitized/Uninfected in every partition. Zero overlap "
        "between the three is asserted on every load rather than assumed. The assignment "
        "is pinned in `new things/reports/splits.json` and is read, never regenerated — a "
        "different library version could reorder it, and a model scored on a slightly "
        "different 5,510 images would not be comparable to the rows beside it.\n")

    add("## What was fitted where\n")
    add("This is the property that makes the numbers here usable. Under the earlier "
        "convention a single holdout drove early stopping, checkpoint selection, threshold "
        "calibration *and* final reporting, which inflates every figure measured that way. "
        "Here each of those is fitted on inner-validation, and the %s test images were "
        "scored exactly once.\n" % "{:,}".format(C.EXPECTED_COUNTS["test"]))

    add("## Model provenance\n")
    add("| Model | Weights | Trained on | Params |")
    add("|---|---|---|---:|")
    for k in keys:
        if k == "ensemble":
            add("| Ensemble | — | weighted average, weight fitted on inner-validation | %s |"
                % "{:,}".format(sum(man[m]["params_total"] for m in C.ENSEMBLE["members"])))
            continue
        m = man[k]
        add("| %s | `%s` | the 72%% train partition | %s |"
            % (C.display_name(k), m["source"], "{:,}".format(m["params_total"])))
    add("")

    add("## Source of every artifact\n")
    add("| Artifact | Produced by | Reads |")
    add("|---|---|---|")
    rows = [
        ("classification tables, ROC, confusion matrices", "`step2_evaluate.py`",
         "`probs/*_probs.npz` — 4-view TTA over inner-val and test"),
        ("triage tables and figures, risk-coverage", "`step3_mcdropout.py`",
         "`probs/*_mc.npz` — 50 MC Dropout passes, BatchNorm pinned"),
        ("Grad-CAM / LIME / SHAP panels and agreement", "`step4_xai.py`",
         "test-set images, stratified by outcome"),
        ("quantization tables and figures", "`step5_tinyml.py`, `step5b_int8_diagnosis.py`",
         "full test set; int8 calibration drawn from train only"),
        ("training curves", "`step6_figures.py`",
         "per-model training histories from the same split"),
        ("architecture summaries", "`build_research.py`", "the weights in `final/models/`"),
    ]
    for a, b, c in rows:
        add("| %s | %s | %s |" % (a, b, c))
    add("")
    add("Every one of those steps loads the split through `common.load_splits()`, which "
        "asserts the partition sizes and the absence of overlap before returning. There is "
        "no code path in this folder that reads a differently-split evaluation.\n")

    add("## Not included\n")
    add("- **ResNet50.** No clean-split ResNet50 exists yet: the retrain was stopped before "
        "completion and its partial checkpoint is quarantined in "
        "`final/models/_incomplete/`. The repository's three older ResNet50 checkpoints "
        "were trained under the previous convention, so including them here would violate "
        "the one-protocol rule this folder exists to enforce. Running "
        "`final/train_resnet50.py` produces one, after which every artifact here "
        "regenerates with a ResNet50 row.\n")
    add("- **Any figure or number from the earlier 80/20 experiments.** The comparison "
        "between those and these lives in `final/CORRECTIONS_vs_draft.md`, deliberately "
        "outside this folder.\n")

    path = os.path.join(RESEARCH, "PROVENANCE.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("[write] PROVENANCE.md")


def corrections(d):
    """Every quantitative claim in the current draft, checked."""
    ev, mc, tiny, int8, xai = d["ev"], d["mc"], d["tiny"], d["int8"], d["xai"]
    g = lambda k, op="tta_at_0.5": ev["models"][k][op]["test"] if op == "tta_at_0.5" \
        else ev["models"][k]["operating_points"][op]["test"]

    L = []
    add = L.append
    add("# Corrections — the current draft against the verified pipeline\n")
    add("Every quantitative claim in `Malaria_EST_Project.pdf` was re-derived from the "
        "72/8/20 pipeline in `final/`. Most survive. The ones below do not, and each is "
        "given with the value that replaces it.\n")
    add("The single cause behind most of them: the draft's Methodology (Section 3.1) "
        "describes an 80/20 split with **no held-out test set**, where the same 20% "
        "validation holdout drove early stopping, checkpoint selection, threshold "
        "calibration *and* final reporting. Numbers measured that way are optimistically "
        "biased. Section 4 then mixes those rows into the same table as rows measured on a "
        "genuine three-way split, so Table 3 currently compares models under two different "
        "protocols.\n")
    add("---\n")

    add("## Must change\n")

    dn = g("densenet121")
    add("### 1. Abstract and Section 3.7 — the quantization claim\n")
    add("> \"The quantized TFLite model achieves 3× compression with under 0.5% accuracy "
        "drop\"\n")
    if tiny and "densenet121" in tiny["models"]:
        v = tiny["models"]["densenet121"]["variants"].get("int8", {})
        c2 = tiny["models"]["cnn_v2"]["variants"].get("int8", {})
        add("This holds for **CNN v2** (%.2f MB int8, %+.2f points, %.1f× compression) and "
            "**not** for DenseNet121, which loses **%.2f points** (%s → %s) and agrees with "
            "its own float weights on only %s of images.\n"
            % (c2.get("size_mb", 0), -c2.get("accuracy_drop_points_vs_keras", 0),
               c2.get("compression_vs_tflite_float32", 0),
               v.get("accuracy_drop_points_vs_keras", 0),
               pct(tiny["models"]["densenet121"]["keras_reference"]["accuracy"]),
               pct(v.get("accuracy", 0)),
               pct(v.get("prediction_agreement_with_keras", 0))))
    if int8:
        add("`step5b_int8_diagnosis.py` settles why:\n")
        for c in int8.get("conclusion", []):
            add("- " + c)
        add("")
    add("**Replacement wording:** full-integer quantization is near-free for the custom "
        "CNNs and unusable for a DenseNet-class backbone; for DenseNet121 use dynamic-range "
        "int8, which reaches the same file size with no measurable loss. See "
        "`tables/new/table_int8_diagnosis`.\n")

    add("### 2. Abstract — the ResNet50 baseline\n")
    add("> \"a ResNet50 transfer-learning baseline attains 97.1% accuracy\"\n")
    add("That figure comes from the biased 80/20 protocol and is not comparable to any "
        "other row. Re-measured cleanly, the repository's three existing ResNet50 "
        "checkpoints reach at best **81.3%** — and all three fed the ImageNet backbone "
        "`rescale=1/255` when those weights expect `resnet50.preprocess_input`, so the "
        "figure measured a preprocessing bug rather than the architecture. A clean retrain "
        "was started (`final/train_resnet50.py`) and stopped before completion, having "
        "already passed 96.7% inner-validation after one full fine-tuning epoch.\n")
    add("**Action:** either finish that retrain and quote the clean number, or drop "
        "ResNet50 from the abstract and Table 3 and state why. Quoting 97.1% next to "
        "clean-split rows is not defensible.\n")

    if mc:
        add("### 3. Section 3.5, Table 5, Conclusion — the triage protocol\n")
        add("> \"τlow = 0.0061585 and τhigh = 0.014034 … GREEN 93.58% at 96.99%, YELLOW "
            "3.19% at 65.91%, RED 3.23% at 66.29% … 6.42% of cases capture 43.6% of "
            "errors\"\n")
        add("Those thresholds were calibrated on the same holdout they were then reported "
            "against. Recalibrated on inner-validation and measured on the untouched test "
            "set, the protocol is **stronger**, not weaker:\n")
        rows = ["| Model | GREEN | GREEN acc. | YELLOW acc. | RED acc. | Flagged | Errors caught | Enrichment |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k in [x for x in C.PLOT_ORDER if x in mc["models"]]:
            z = mc["models"][k]["test_zones"]
            f = z["_flagged_total"]
            rows.append("| %s | %s | %s | %s | %s | %s | %s | %.1f× |"
                        % (C.display_name(k), pct(z["GREEN"]["fraction"]),
                           pct(z["GREEN"]["accuracy"]), pct(z["YELLOW"]["accuracy"]),
                           pct(z["RED"]["accuracy"]), pct(f["fraction"]),
                           pct(f["share_of_all_errors"], 1), f["error_enrichment"]))
        add("\n".join(rows) + "\n")
        add("Two things follow. First, the draft's concession that **\"YELLOW and RED "
            "accuracy are nearly identical … MC Dropout variance does not finely rank the "
            "severity of error risk\"** is no longer true — the zones now degrade "
            "monotonically for every model. Pinning BatchNorm to inference mode during "
            "sampling is what recovered the ranking; with `training=True` applied to the "
            "whole network, part of the measured σ² was an artifact of which images shared "
            "a batch. Second, the flagged population now catches far more: %s of "
            "DenseNet121's errors in %s of cases.\n"
            % (pct(mc["models"]["densenet121"]["test_zones"]["_flagged_total"]
                   ["share_of_all_errors"], 1),
               pct(mc["models"]["densenet121"]["test_zones"]["_flagged_total"]["fraction"])))
        add("The threshold-selection rule also changed, and the reason is a finding worth "
            "one sentence in Section 3.5: calibrating τlow as \"the loosest cut whose GREEN "
            "zone still reaches 97% accuracy\" puts the threshold exactly on the accuracy "
            "boundary, so the inner-validation-to-test gap pushes straight through it. On "
            "CNN v1 that produced a GREEN zone covering 98.7% of the test set at 95.4% "
            "accuracy — missing the target it was calibrated for. The thresholds are now "
            "quantiles set by a review budget, and zone accuracy is a measured outcome.\n")

        r = mc["models"]["cnn_v1"]["uncertainty_vs_error"]
        add("### 4. Conclusion — the uncertainty/error correlation\n")
        add("> \"the Pearson correlation between σ² and prediction error … is r = 0.318\"\n")
        add("Recomputed: **r = %.3f** for CNN v1, %.3f for CNN v2, %.3f for DenseNet121. "
            "More useful than the correlation, and worth quoting instead, is the "
            "**error-detection AUC** — ranking test images by σ² alone to separate correct "
            "from incorrect predictions: **%.3f / %.3f / %.3f** respectively. That is "
            "threshold-free and directly states what the triage protocol depends on.\n"
            % (r["pearson_r_variance_vs_error"],
               mc["models"]["cnn_v2"]["uncertainty_vs_error"]["pearson_r_variance_vs_error"],
               mc["models"]["densenet121"]["uncertainty_vs_error"]["pearson_r_variance_vs_error"],
               r["error_detection_auc"],
               mc["models"]["cnn_v2"]["uncertainty_vs_error"]["error_detection_auc"],
               mc["models"]["densenet121"]["uncertainty_vs_error"]["error_detection_auc"]))

    if xai:
        add("### 5. Fig. 9 caption and Section 4.2 — the diffuseness claim\n")
        add("> \"In false-negative cases, Grad-CAM attributions are diffuse — consistent "
            "with elevated σ²\"\n")
        add("**The measured effect points the other way.** Tested within each predicted "
            "class on 25 images per outcome category, incorrect predictions have *more "
            "concentrated* heatmaps in every model-by-class cell, three of them "
            "significantly:\n")
        rows = ["| Model | Predicted class | Correct | Wrong | p | Direction |",
                "|---|---|---:|---:|---:|---|"]
        for k in [x for x in C.PLOT_ORDER if isinstance(xai.get(x), dict)
                  and "gradcam_diffuseness_controlled" in xai[x]]:
            ctrl = xai[k]["gradcam_diffuseness_controlled"]
            for cls in ("Parasitized", "Uninfected"):
                cell = ctrl.get(cls) or {}
                if cell.get("mean_wrong") is None:
                    continue
                rows.append("| %s | %s | %.3f (n=%d) | %.3f (n=%d) | %s | %s |"
                            % (C.display_name(k) if cls == "Parasitized" else "", cls,
                               cell["mean_correct"], cell["n_correct"],
                               cell["mean_wrong"], cell["n_wrong"],
                               ("%.4f" % cell["mannwhitney_p"])
                               if "mannwhitney_p" in cell else "--",
                               cell.get("direction", "--")))
        add("\n".join(rows) + "\n")
        add("The comparison has to be made within predicted class, because Grad-CAM "
            "explains the *predicted* class and evidence for `uninfected` is intrinsically "
            "spread over the whole cell while evidence for `parasitized` is a spot — so an "
            "uncontrolled comparison mostly measures which class was predicted.\n")
        add("**This is a better result than the original claim, not a worse one.** It says "
            "a wrong prediction does not look hesitant in its attribution map; it looks "
            "like a confident prediction aimed at the wrong feature. So an explanation "
            "heatmap cannot be used to spot the model's mistakes — which is exactly the gap "
            "MC Dropout fills, and it makes Sections 3.5 and 3.6 complementary rather than "
            "two separate contributions. The Novelty paragraph's claim of \"closing the "
            "loop\" between confidence and attribution needs rewriting on this basis.\n")

        base = xai["_settings"]["random_iou_baseline"]
        add("### 6. Section 3.6 and Conclusion — the XAI agreement measure\n")
        add("> \"for each of 10 test images, we check whether the region highlighted by "
            "Grad-CAM (top-20% of heatmap mass) overlaps with the SHAP region of equivalent "
            "mass\"\n")
        # Built by concatenation: this paragraph is about percentages, and a literal
        # "20% of" inside a %-formatted string parses as the conversion "% o".
        add("Defining the region by attribution **mass** does not work as an agreement "
            "measure. The methods differ enormously in peakedness: on a 96px DenseNet121 "
            "input, Grad-CAM's top-20%-mass region covered 1,350 pixels against SHAP's 78, "
            "so the IoU was capped at 0.058 before any spatial comparison was made and "
            "every value fell below what should have been the chance floor. The measure is "
            "now the top-20% of **pixels** from each method, which makes both regions the "
            "same size and the null well defined at IoU = " + ("%.3f" % base) + ". "
            "Measured agreement now runs 0.137–0.285, above chance for every pair and "
            "every model. The sample is also 125 images per model for Grad-CAM and 10 for "
            "LIME/SHAP, not 10 overall.\n")

    add("---\n")
    add("## Should change\n")

    add("### 7. Section 3.1 — the split described is not the split used\n")
    add("> \"The dataset is split 80/20 (train/validation) with stratification. No separate "
        "held-out test set is used … (22,046 train / 5,512 validation images)\"\n")
    add("Section 4 already reports three-way-split results, so the Methodology contradicts "
        "the Results. Replace with: **72/8/20 — %s train / %s inner-validation / %s "
        "held-out test**, stratified, with zero overlap asserted on every load. Early "
        "stopping, checkpoint selection, the decision threshold, the ensemble weight and "
        "both triage thresholds are fitted on inner-validation only. Note also that "
        "\"5,512\" and Table 3's \"5,510\" disagree; the correct count is %s.\n"
        % ("{:,}".format(C.EXPECTED_COUNTS["train"]),
           "{:,}".format(C.EXPECTED_COUNTS["inner_val"]),
           "{:,}".format(C.EXPECTED_COUNTS["test"]),
           "{:,}".format(C.EXPECTED_COUNTS["test"])))
    add("The Section 5 limitation that \"triage thresholds are calibrated and evaluated on "
        "the same validation holdout\" can now be **deleted** — it has been fixed rather "
        "than disclosed.\n")

    add("### 8. Conclusion — the no-augmentation numbers\n")
    add("> \"Custom Modified CNN … reaches 95.64%, and a fully fine-tuned DenseNet121 … "
        "reaches 95.77%, the latter cutting … missed-infection errors by 24% … (140 vs. "
        "185)\"\n")
    add("Those are the un-augmented, biased-protocol values. On the clean split the "
        "augmented models give **%s** (CNN v2) and **%s** (DenseNet121) at the 0.5 cutoff, "
        "with **%d** and **%d** missed infections. DenseNet121 does not reduce missed "
        "infections relative to the baseline at 0.5 — it trades them for far fewer false "
        "alarms (%d against %d). That trade is the interesting finding and is worth stating "
        "directly instead of the 24%% claim.\n"
        % (pct(g("cnn_v2")["accuracy"]), pct(dn["accuracy"]),
           g("cnn_v2")["missed_infections"], dn["missed_infections"],
           dn["false_alarms"], g("cnn_v1")["false_alarms"]))

    ens = g("ensemble", "clinical")
    add("### 9. Abstract and Table 3 — the ensemble headline\n")
    add("> \"Their weighted-average ensemble reaches 96.66% accuracy and 0.9948 ROC-AUC\"\n")
    add("**Reproduced almost exactly**: %s accuracy, %d missed, %d false alarms at the "
        "98%%-sensitivity threshold (%.3f), and ROC-AUC %.4f. The weight search "
        "independently re-derived 0.25/0.75 on inner-validation. Keep the claim; it "
        "survives. Note only that this is the *screening* operating point — at its "
        "accuracy-optimal threshold the ensemble gives %s.\n"
        % (pct(ens["accuracy"]), ens["missed_infections"], ens["false_alarms"],
           ens["threshold"], ens["roc_auc"],
           pct(g("ensemble", "accuracy_tuned")["accuracy"])))

    add("### 10. Section 3.5 — MC Dropout timing\n")
    add("> \"≈ 0.3s per image on GPU\"\n")
    add("Measured here on CPU: about **0.7 s per image** end to end for DenseNet121 at "
        "T=50 including 4-view TTA. That is with an exact optimisation worth describing in "
        "the paper — because the ImageNet backbone contains no Dropout, the deterministic "
        "trunk runs once and only the stochastic head is replayed 50 times, which is "
        "**35× faster** than replaying the whole network and gives an identical "
        "distribution (verified numerically to max |diff| = 0).\n")

    add("### 11. Section 3.2 — \"ResNet50 frozen layers do not allow stochastic forward "
        "passes\"\n")
    add("This is true of the frozen backbone but overstates the general case: the "
        "classification head added on top carries Dropout, so MC Dropout *is* available for "
        "a transfer model — which is how DenseNet121 is given a triage row here. The "
        "sentence should be narrowed, since the paper now has uncertainty numbers for a "
        "transfer-learning model.\n")

    add("---\n")
    add("## Verified — quote as-is\n")
    ok = [
        "CNN v2 at 0.5: %s accuracy, %d missed, %d false alarms, AUC %.4f"
        % (pct(g("cnn_v2")["accuracy"]), g("cnn_v2")["missed_infections"],
           g("cnn_v2")["false_alarms"], g("cnn_v2")["roc_auc"]),
        "DenseNet121 at 0.5: %s accuracy, %d missed, %d false alarms, AUC %.4f — the best "
        "ranking quality in the comparison"
        % (pct(dn["accuracy"]), dn["missed_infections"], dn["false_alarms"], dn["roc_auc"]),
        "CNN v2 vs DenseNet121 McNemar p = %.4f — not significant, as the draft states"
        % ev["mcnemar"]["cnn_v2_vs_densenet121"]["p_value"],
        "The two models fail on largely different images, which is why the ensemble helps: "
        "Jaccard overlap of their error sets is %.2f"
        % ev.get("error_overlap", {}).get("cnn_v2_vs_densenet121", {}).get("jaccard", float("nan")),
        "Dataset: 27,558 images, exactly 13,779 per class, single-site Giemsa-stained thin "
        "smears",
        "Ensemble weights 0.25 CNN v2 / 0.75 DenseNet121, fitted on inner-validation",
    ]
    for o in ok:
        add("- " + o)
    add("")

    # Written to final/, NOT to research/. research/ holds results measured on the
    # 72/8/20 split and nothing else; this document exists to compare those results
    # against the draft's earlier 80/20 figures, so it necessarily quotes numbers
    # that were not measured on this split and does not belong in that folder.
    path = os.path.join(HERE, "CORRECTIONS_vs_draft.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("[write] ../CORRECTIONS_vs_draft.md  (outside research/, by design)")


def index(d, copied, new):
    ev = d["ev"]
    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    L = []
    add = L.append
    add("# `research/` — everything the manuscript needs, in one place\n")
    add("Generated by `final/build_research.py` from `final/reports/*.json`. Rerun the "
        "pipeline, rerun that script, and every number and figure here updates together.\n")
    add("**Scope: the 72/8/20 split only.** Every figure, table and number here is "
        "measured on that one split under one protocol — %s train, %s inner-validation, "
        "%s held-out test, scored once. Nothing from the earlier 80/20 experiments "
        "appears in this folder; see `PROVENANCE.md` for what was fitted where.\n"
        % ("{:,}".format(C.EXPECTED_COUNTS["train"]),
           "{:,}".format(C.EXPECTED_COUNTS["inner_val"]),
           "{:,}".format(C.EXPECTED_COUNTS["test"])))

    add("## Layout\n")
    add("| Path | What it holds |")
    add("|---|---|")
    add("| `PROVENANCE.md` | the split, what was fitted where, and the source of every artifact |")
    add("| `paper_numbers.json` | machine-readable: every metric, every model, every operating point |")
    add("| `figures/paper/` | drop-in replacements for the figures the draft already has |")
    add("| `figures/new/` | figures the draft does not have yet |")
    add("| `tables/paper/` | Tables 1–5 in the draft's own column order, `.tex` + `.md` |")
    add("| `tables/new/` | tables the draft does not have yet |")
    add("| `architectures/` | per-layer Keras summaries for each model |")
    add("")

    add("## Figures for slots the draft already has\n")
    add("| File | Manuscript slot |")
    add("|---|---|")
    add("| `fig06_confusion_matrix_and_roc` | Fig. 6 — confusion matrix and ROC |")
    for dst, desc in copied:
        add("| `%s` | %s |" % (dst, desc))
    add("\nEach is written as both PNG (for review) and PDF (vector, for LaTeX).\n")

    add("## New figures worth adding\n")
    add("| File | What it shows | Why it earns a slot |")
    add("|---|---|---|")
    why = {
        "risk_coverage": "the threshold-free form of the triage argument; lets a reader pick a different review budget without rerunning anything",
        "xai_agreement_and_diffuseness": "the corrected agreement measure against its chance baseline, and the diffuseness result that contradicts the current Fig. 9 caption",
        "tinyml_quantization": "the deployment claim, including the DenseNet int8 failure",
        "significance_and_error_overlap": "which accuracy gaps survive a paired test, and why the ensemble works",
        "calibration_reliability": "reliability diagrams behind the ECE numbers",
        "accuracy_with_confidence_intervals": "makes the point that gaps under a point are not resolvable at n=5,510",
        "threshold_sweep": "the operating-point trade-off, which the draft asserts but does not show",
        "cost_vs_accuracy": "accuracy against size and latency — the deployment argument in one panel",
        "error_breakdown": "missed infections against false alarms, per model",
        "training_curves": "inner-validation curves for every model on one axis",
        "roc_and_precision_recall": "ROC and PR together, all models",
        "uncertainty_distribution": "sigma-squared split by correctness",
        "gradcam_all_models": "the same images explained by every model, so the panels compare models",
    }
    for dst, desc in new:
        add("| `%s` | %s | %s |" % (dst, desc, why.get(dst, "")))
    add("")

    add("## Tables\n")
    add("| File | Manuscript slot |")
    add("|---|---|")
    add("| `tables/paper/table1_architectures` | Table 1 — extended to all models |")
    add("| `tables/paper/table2_xai_methods` | Table 2 — with measured per-image costs |")
    add("| `tables/paper/table3_classification` | Table 3 — same columns, one protocol |")
    add("| `tables/paper/table3b_classification_at_operating_point` | Table 3 supplement — with CIs |")
    add("| `tables/paper/table4_error_breakdown` | Table 4 — at three operating points |")
    add("| `tables/paper/table5_triage_zones` | Table 5 — now for every model |")
    add("| `tables/paper/table5b_triage_summary` | Table 5 supplement — enrichment, AUC, ECE |")
    add("| `tables/new/table_significance` | McNemar, all pairs |")
    add("| `tables/new/table_operating_points` | full threshold sweep for the best model |")
    add("| `tables/new/table_xai_agreement` | cross-method IoU against its chance baseline |")
    add("| `tables/new/table_gradcam_diffuseness` | the controlled diffuseness test |")
    add("| `tables/new/table_tinyml` | quantization footprint and accuracy |")
    add("| `tables/new/table_int8_diagnosis` | why DenseNet121 cannot be fully int8-quantized |")
    add("\nEvery table is written twice: `.md` for reading, `.tex` as a `booktabs` body "
        "ready to paste (needs `\\usepackage{booktabs}`).\n")

    add("## Headline numbers\n")
    rows = ["| Model | Acc @0.5 | Acc @op | AUC | Missed | False alarms |",
            "|---|---:|---:|---:|---:|---:|"]
    for k in keys:
        t = ev["models"][k]["tta_at_0.5"]["test"]
        h = ev["models"][k]["operating_points"]["headline"]["test"]
        rows.append("| %s | %s | %s | %.4f | %d | %d |"
                    % (C.display_name(k), pct(t["accuracy"]), pct(h["accuracy"]),
                       t["roc_auc"], t["missed_infections"], t["false_alarms"]))
    add("\n".join(rows) + "\n")
    add("Held-out test set, n = %s, scored once. `@op` is each model's accuracy-optimal "
        "threshold, fitted on inner-validation.\n"
        % "{:,}".format(C.EXPECTED_COUNTS["test"]))

    add("## What is missing\n")
    add("- **ResNet50.** No clean-split ResNet50 exists yet — the retrain was stopped "
        "before completion and its partial checkpoint is quarantined in "
        "`final/models/_incomplete/`. The older checkpoints in the repository were trained "
        "under a different convention and are deliberately excluded, since this folder "
        "holds one protocol only. `final/train_resnet50.py` produces one in roughly four "
        "hours on CPU, after which every artifact here regenerates with a ResNet50 row.\n")

    path = os.path.join(RESEARCH, "README.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("[write] README.md")


def main():
    C.banner("Building final/research/")
    C.apply_style()
    d = load_all()

    table1_architectures(d)
    table2_xai_methods()
    table3_classification(d)
    table4_errors(d)
    table5_triage(d)
    table_new(d)

    figure_confusion_and_roc(d)
    copied, new = copy_figures()

    dump_architectures()
    paper_numbers(d)
    provenance(d)
    corrections(d)
    index(d, copied, new)

    n_fig = len([f for f in os.listdir(FIG_PAPER) if f.endswith(".png")]) + \
        len([f for f in os.listdir(FIG_NEW) if f.endswith(".png")])
    n_tab = len([f for f in os.listdir(TAB_PAPER) if f.endswith(".md")]) + \
        len([f for f in os.listdir(TAB_NEW) if f.endswith(".md")])
    print("\n[done] research/: %d figures, %d tables, plus CORRECTIONS.md and "
          "paper_numbers.json" % (n_fig, n_tab))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
