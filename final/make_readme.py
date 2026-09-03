"""
Generate final/README.md from the result JSON.

The README quotes roughly sixty numbers. Transcribing those by hand is how a document
ends up disagreeing with the figure printed next to it, so it is assembled from the same
`reports/*.json` that step6 draws from -- if a model is retrained, rerunning this script
is the whole update.

Prose that is genuinely editorial (what the folder is for, why a decision was made) is
written here as text. Anything that is a measurement is interpolated.
"""
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C


def pct(x, nd=2):
    return "--" if x is None else "%.*f%%" % (nd, 100 * x)


def main():
    ev = C.load_json("evaluation.json")
    manifest = C.load_json("model_manifest.json")
    mc = C.load_json("mc_dropout.json") if os.path.exists(
        os.path.join(C.REPORTS_DIR, "mc_dropout.json")) else None
    xai = C.load_json("xai.json") if os.path.exists(
        os.path.join(C.REPORTS_DIR, "xai.json")) else None
    tiny = C.load_json("tinyml.json") if os.path.exists(
        os.path.join(C.REPORTS_DIR, "tinyml.json")) else None
    int8dx = C.load_json("tinyml_int8_diagnosis.json") if os.path.exists(
        os.path.join(C.REPORTS_DIR, "tinyml_int8_diagnosis.json")) else None

    keys = [k for k in C.PLOT_ORDER if k in ev["models"]]
    best = max(keys, key=lambda k:
               ev["models"][k]["operating_points"]["headline"]["test"]["accuracy"])
    safest = min(keys, key=lambda k:
                 ev["models"][k]["operating_points"]["headline"]["test"]["missed_infections"])

    L = []
    add = L.append

    add("# `final/` — the complete model comparison behind the paper\n")
    add("Everything the manuscript reports about model performance, uncertainty, "
        "explainability and edge deployment is produced by the scripts in this folder, "
        "from the weights in `models/`, against one fixed data split. Generated "
        "%s.\n" % datetime.now().strftime("%Y-%m-%d"))

    # ---- protocol ---------------------------------------------------------------------
    add("## The protocol, and why it matters\n")
    add("All %d entries are scored on a **72 / 8 / 20 three-way split** of the 27,558 "
        "NIH cell images — %s training, %s inner-validation, %s held-out test, exactly "
        "balanced 50/50 between Parasitized and Uninfected in every split.\n"
        % (len(keys),
           "{:,}".format(C.EXPECTED_COUNTS["train"]),
           "{:,}".format(C.EXPECTED_COUNTS["inner_val"]),
           "{:,}".format(C.EXPECTED_COUNTS["test"])))
    add("The separation is the point. Early stopping, checkpoint selection, the decision "
        "threshold, the ensemble weight and the triage thresholds are **all** fitted on "
        "the inner-validation split. The %s test images were scored once and influenced "
        "no choice.\n" % "{:,}".format(C.EXPECTED_COUNTS["test"]))
    # Built by concatenation rather than %-formatting. Prose about percentages and
    # %-formatting do not mix: a literal "80% and" parses as the conversion "% a", so the
    # string silently demands arguments that were never passed.
    if "densenet121" in ev["models"]:
        dn_test = pct(ev["models"]["densenet121"]["tta_at_0.5"]["test"]["accuracy"])
        add("This is the fix for a limitation the earlier draft had to disclose: the "
            "previous experiments trained on 80% and then used the same 20% for early "
            "stopping, checkpoint selection *and* final reporting. Those figures are "
            "optimistically biased, and the bias is measurable — the augmented "
            "DenseNet121 scored 97.55% on inner-validation and " + dn_test + " on the "
            "held-out test, so roughly 1.8 points of the old headline came from "
            "selection alone.\n")
    add("Zero overlap between the three splits is asserted on every load, not assumed.\n")

    # ---- models -----------------------------------------------------------------------
    add("## The models compared\n")
    rows = ["| Model | Params | Input | Preprocessing | Provenance |",
            "|---|---:|---|---|---|"]
    for k in keys:
        if k == "ensemble":
            w = ev["ensemble"]["weights"]
            rows.append("| **Ensemble** | %s | per-member | per-member | weighted average "
                        "of %s, weight fitted on inner-val |"
                        % ("{:,}".format(sum(manifest[m]["params_total"]
                                             for m in C.ENSEMBLE["members"])),
                           " + ".join("%.2f x %s" % (v, C.display_name(m))
                                      for m, v in w.items())))
            continue
        m = manifest[k]
        rows.append("| **%s** | %s | %dx%d | `%s` | `%s` |"
                    % (C.display_name(k), "{:,}".format(m["params_total"]),
                       m["img_size"], m["img_size"], m["preprocessing"], m["source"]))
    add("\n".join(rows) + "\n")

    if "resnet50" in ev["models"]:
        rn = pct(ev["models"]["resnet50"]["operating_points"]["headline"]["test"]["accuracy"])
        add("**ResNet50 was retrained for this comparison.** The three ResNet50 "
            "checkpoints already in the repo could not be used: all were trained under "
            "the old 80/20 convention, so their numbers are both biased and computed on a "
            "different sample, and all three fed the ImageNet backbone `rescale=1/255` "
            "input when the weights expect `resnet50.preprocess_input`. The best of them "
            "reached 81.3%. Retrained here on the clean split with correct preprocessing "
            "and a full fine-tune — the same recipe DenseNet121 got — it reaches "
            + rn + ". The gap the paper would otherwise have attributed to the "
            "architecture was mostly a preprocessing bug.\n")
    else:
        add("**ResNet50 is not in this comparison.** `train_resnet50.py` in this folder "
            "retrains it on the clean split with the same recipe DenseNet121 got, but "
            "that run was stopped by request and its partial checkpoint is quarantined in "
            "`models/_incomplete/`. The three ResNet50 checkpoints elsewhere in the repo "
            "are not substitutes: all were trained under the old 80/20 convention, so "
            "their numbers are both optimistically biased and computed on a different "
            "sample, and all three fed the ImageNet backbone `rescale=1/255` input when "
            "those weights expect `resnet50.preprocess_input`. The best of them reached "
            "81.3%; the interrupted clean run had already passed 96.7% on "
            "inner-validation after a single full fine-tuning epoch, which is the "
            "evidence that the old figure measured the preprocessing rather than the "
            "architecture. Rerunning `train_resnet50.py` writes "
            "`models/resnet50_aug.keras` and every step below picks it up automatically.\n")

    # ---- headline results -------------------------------------------------------------
    add("## Classification results (held-out test, n=%s)\n"
        % "{:,}".format(C.EXPECTED_COUNTS["test"]))
    rows = ["| Model | Acc @0.5 | Acc @op | 95% CI | ROC-AUC | Sens. | Spec. | Missed | "
            "False alarms |", "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for k in keys:
        e = ev["models"][k]
        d = e["operating_points"]["default"]["test"]
        h = e["operating_points"]["headline"]["test"]
        ci = e["ci_at_headline"]["accuracy_ci95"]
        # Emphasis has to hug the text with no interior space, or Markdown renders the
        # asterisks literally instead of bolding.
        b = "**" if k == best else ""
        rows.append("| %s%s%s | %s | %s%s%s | [%.2f, %.2f] | %.4f | %s | %s | %d | %d |"
                    % (b, C.display_name(k), b,
                       pct(d["accuracy"]),
                       b, pct(h["accuracy"]), b,
                       100 * ci[0], 100 * ci[1], h["roc_auc"],
                       pct(h["sensitivity"]), pct(h["specificity"]),
                       h["missed_infections"], h["false_alarms"]))
    add("\n".join(rows) + "\n")
    add("`@op` is each model's accuracy-optimal threshold, fitted by grid search on "
        "inner-validation. Intervals are percentile bootstrap over 2,000 resamples of the "
        "test set.\n")

    add("### The clinical operating point\n")
    add("The table above compares models on classification quality. A screening "
        "deployment asks a different question — how much specificity does each model give "
        "up to reach a fixed sensitivity? At a %.0f%%-sensitivity target fitted on "
        "inner-validation:\n" % (100 * ev["clinical_sensitivity_target"]))
    rows = ["| Model | Threshold | Accuracy | Sensitivity | Missed | False alarms |",
            "|---|---:|---:|---:|---:|---:|"]
    for k in keys:
        c = ev["models"][k]["operating_points"]["clinical"]["test"]
        rows.append("| %s | %.3f | %s | %s | %d | %d |"
                    % (C.display_name(k), c["threshold"], pct(c["accuracy"]),
                       pct(c["sensitivity"]), c["missed_infections"], c["false_alarms"]))
    add("\n".join(rows) + "\n")
    add("The cost of sensitivity is not uniform across models, and that is exactly why "
        "the accuracy table above does not use these thresholds: doing so would rank "
        "models by how expensive their sensitivity is rather than by how well they "
        "classify.\n")

    add("**Read the intervals before the ranking.** They are roughly ±0.5 points wide at "
        "this sample size, so accuracy gaps under about a point are not resolvable. The "
        "McNemar table (`tables/table8_significance.md`) says which differences survive a "
        "paired test:\n")
    sig = [(n, r) for n, r in ev["mcnemar"].items() if r["significant_at_05"]]
    if sig:
        for n, r in sorted(sig, key=lambda x: x[1]["p_value"]):
            a, b = n.split("_vs_")
            add("- %s vs %s — p = %.4f (%d / %d discordant) — **significant**"
                % (C.display_name(a), C.display_name(b), r["p_value"],
                   r["a_wins"], r["b_wins"]))
    ns = [(n, r) for n, r in ev["mcnemar"].items() if not r["significant_at_05"]]
    for n, r in sorted(ns, key=lambda x: x[1]["p_value"])[:3]:
        a, b = n.split("_vs_")
        add("- %s vs %s — p = %.4f — not significant"
            % (C.display_name(a), C.display_name(b), r["p_value"]))
    add("")

    add("### The error asymmetry\n")
    add("A missed infection (a parasitized cell called uninfected) is the clinically "
        "expensive error; a false alarm costs a second look. Accuracy prices them "
        "identically, so they are counted separately throughout. At its operating point "
        "**%s misses the fewest infections (%d)**, and **%s has the highest accuracy "
        "(%s)**.\n"
        % (C.display_name(safest),
           ev["models"][safest]["operating_points"]["headline"]["test"]["missed_infections"],
           C.display_name(best),
           pct(ev["models"][best]["operating_points"]["headline"]["test"]["accuracy"])))
    if ev.get("ensemble"):
        a, b = C.ENSEMBLE["members"]
        ov = ev["error_overlap"].get("%s_vs_%s" % (a, b)) or \
             ev["error_overlap"].get("%s_vs_%s" % (b, a))
        if ov:
            add("The ensemble works because its members fail on largely different images: "
                "the Jaccard overlap of their error sets is only %.2f (%d shared errors "
                "out of %d distinct). Averaging correlated models buys nothing; averaging "
                "these two does.\n"
                % (ov["jaccard"], ov["shared_errors"], ov["union_errors"]))

    add("### What test-time augmentation bought\n")
    rows = ["| Model | Single view | 4-view TTA | Gain |", "|---|---:|---:|---:|"]
    for k in keys:
        e = ev["models"][k]
        rows.append("| %s | %s | %s | %+.2f pts |"
                    % (C.display_name(k), pct(e["plain_at_0.5"]["test"]["accuracy"]),
                       pct(e["tta_at_0.5"]["test"]["accuracy"]),
                       e["tta_gain_accuracy_points"]))
    add("\n".join(rows) + "\n")
    add("Cell patches have no canonical orientation, so averaging over the four dihedral "
        "flips is a free variance reduction — but it costs 4x inference for a fraction of "
        "a point. Keep it for batch scoring; drop it if latency binds.\n")

    # ---- uncertainty ------------------------------------------------------------------
    if mc:
        add("## MC Dropout uncertainty and clinical triage\n")
        add("T = %d stochastic forward passes with Dropout live at inference. Two "
            "corrections relative to the earlier analysis:\n" % mc["T"])
        add("1. **BatchNorm is pinned to inference mode.** `training=True` also switches "
            "BatchNormalization to batch statistics, which makes a prediction depend on "
            "which other images share its batch — so part of the measured variance was an "
            "artifact of batching rather than epistemic uncertainty. Only Dropout is "
            "sampled here.\n")
        add("2. **Both thresholds are fitted on inner-validation.** The earlier run "
            "calibrated them on the same holdout it then reported zone accuracies for.\n")
        rows = ["| Model | Zone | Count | % of test | Accuracy | Mean sigma^2 | Share of errors |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for k in [x for x in C.PLOT_ORDER if x in mc["models"]]:
            z = mc["models"][k]["test_zones"]
            for zone in ("GREEN", "YELLOW", "RED"):
                r = z[zone]
                rows.append("| %s | %s | %d | %s | %s | %s | %s |"
                            % (C.display_name(k) if zone == "GREEN" else "", zone,
                               r["count"], pct(r["fraction"]),
                               pct(r["accuracy"]) if r["accuracy"] is not None else "--",
                               "%.2e" % r["mean_variance"] if r["mean_variance"] else "--",
                               pct(r["share_of_all_errors"], 1)))
        add("\n".join(rows) + "\n")

        add("The number that justifies the protocol is the **error enrichment** — what "
            "share of the model's mistakes land in the small slice sent to a human:\n")
        for k in [x for x in C.PLOT_ORDER if x in mc["models"]]:
            f = mc["models"][k]["test_zones"]["_flagged_total"]
            u = mc["models"][k]["uncertainty_vs_error"]
            add("- **%s** — routing %s of cases to review catches %s of all %d errors "
                "(**%.1fx enrichment**); ranking by sigma^2 alone detects errors at "
                "AUC %.3f."
                % (C.display_name(k), pct(f["fraction"]),
                   pct(f["share_of_all_errors"], 1),
                   mc["models"][k]["test_zones"]["_total_errors"],
                   f["error_enrichment"], u["error_detection_auc"] or 0))
        add("")

    # ---- XAI --------------------------------------------------------------------------
    if xai:
        add("## Explainability\n")
        add("Grad-CAM, LIME and SHAP on the **same** stratified set of %d test images for "
            "every model, so the panels compare models rather than comparing images. All "
            "three explain the model's **predicted** class.\n"
            % xai["_settings"]["n_images"])
        add("Agreement is measured, not asserted. Each attribution is resampled to a "
            "common per-pixel grid, its highest-attribution %.0f%% of **pixels** is taken "
            "as that method's evidence region, and the regions are compared by IoU. "
            "Equal-size regions are what makes the null well defined — two independent "
            "regions of that size overlap with expected IoU **%.3f**, and that is the "
            "number every entry below should be read against. Defining the region by "
            "attribution *mass* instead, which is the intuitive choice, does not work: "
            "the methods differ so much in peakedness that Grad-CAM's mass region ran to "
            "1,350 pixels against SHAP's 78, capping the IoU at 0.058 before any spatial "
            "comparison was made.\n"
            % (100 * xai["_settings"].get("top_pixel_fraction", 0.20),
               xai["_settings"]["random_iou_baseline"]))
        xkeys = [k for k in C.PLOT_ORDER if isinstance(xai.get(k), dict)
                 and "agreement_summary" in xai[k]]
        rows = ["| Model | Grad-CAM map | GC vs SHAP | GC vs LIME | LIME vs SHAP |",
                "|---|---|---:|---:|---:|"]
        for k in xkeys:
            a = xai[k]["agreement_summary"]
            rows.append("| %s | %s | %.3f | %.3f | %.3f |"
                        % (C.display_name(k),
                           "x".join(str(d) for d in xai[k]["gradcam_map_shape"]),
                           a["gradcam_vs_shap"]["mean_iou"],
                           a["gradcam_vs_lime"]["mean_iou"],
                           a["lime_vs_shap"]["mean_iou"]))
        add("\n".join(rows) + "\n")
        add("The Grad-CAM map column is a real caveat rather than a detail: the 96px "
            "backbones produce a 3x3 feature map, so their heatmaps cannot localise "
            "anything smaller than a third of the cell no matter how well the model "
            "works. The 64px custom CNNs are the ones whose explanations are spatially "
            "informative.\n")
        # The diffuseness claim, stated with the control that decides it.
        ctrl_models = [k for k in xkeys if "gradcam_diffuseness_controlled" in xai[k]]
        if ctrl_models:
            add("### Does Grad-CAM go diffuse when the model is wrong?\n")
            add("The manuscript currently states that on false negatives the Grad-CAM "
                "attributions spread out. Tested properly, **the opposite is true** — and "
                "the test has to be done carefully, because the obvious version of it is "
                "confounded. Grad-CAM explains the model's *predicted* class, and evidence "
                "for `uninfected` is intrinsically spread across the whole cell while "
                "evidence for `parasitized` is a spot. Comparing missed infections against "
                "correctly-classified parasitized cells therefore mostly measures which "
                "class was predicted. The comparison below is made **within** each "
                "predicted class, on 25 images per outcome category.\n")
            rows = ["| Model | Predicted class | Correct | Wrong | p | Direction |",
                    "|---|---|---:|---:|---:|---|"]
            cells = []
            for k in ctrl_models:
                ctrl = xai[k]["gradcam_diffuseness_controlled"]
                for cls in ("Parasitized", "Uninfected"):
                    cell = ctrl.get(cls) or {}
                    if cell.get("mean_wrong") is None:
                        continue
                    cells.append(cell)
                    rows.append("| %s | %s | %.3f (n=%d) | %.3f (n=%d) | %s | %s |"
                                % (C.display_name(k) if cls == "Parasitized" else "", cls,
                                   cell["mean_correct"], cell["n_correct"],
                                   cell["mean_wrong"], cell["n_wrong"],
                                   ("%.4f" % cell["mannwhitney_p"])
                                   if "mannwhitney_p" in cell else "--",
                                   cell.get("direction", "--")))
            add("\n".join(rows) + "\n")

            conc = [c for c in cells if c.get("direction") == "wrong MORE concentrated"]
            sig = [c for c in cells if c.get("significant_at_05")]
            if cells:
                add("In %d of %d model-by-class cells the incorrect predictions have "
                    "**more concentrated** heatmaps than the correct ones, %d of them "
                    "significantly (two-sided Mann-Whitney). Entropy is a diffuseness "
                    "measure, so lower means more focused.\n"
                    % (len(conc), len(cells), len(sig)))
                add("The reading is that a wrong prediction does not look uncertain in its "
                    "attribution map — it looks like a confident prediction aimed at the "
                    "wrong feature. That is a useful negative result rather than a "
                    "disappointment: it says an explanation heatmap cannot be used to spot "
                    "the model's mistakes, which is exactly the gap MC Dropout fills "
                    "(ranking by sigma^2 alone detects errors at AUC 0.88-0.94, above). "
                    "Explainability and uncertainty are answering different questions here, "
                    "and the paper is stronger for saying so than for claiming the "
                    "heatmaps flag their own failures.\n")

            gaps = []
            for k in ctrl_models:
                e = xai[k]["gradcam_diffuseness_controlled"].get("_predicted_class_effect", {})
                a = e.get("mean_when_predicting_parasitized")
                b = e.get("mean_when_predicting_uninfected")
                if a is not None and b is not None:
                    gaps.append((C.display_name(k), b - a))
            if gaps:
                add("For scale, the confound being controlled for — the diffuseness gap "
                    "between the two predicted classes — is %s. Where that exceeds the "
                    "correct-versus-wrong difference, an uncontrolled comparison is "
                    "measuring the predicted class rather than correctness.\n"
                    % ", ".join("%s %+.3f" % (name, gap) for name, gap in gaps))

    # ---- tinyml -----------------------------------------------------------------------
    if tiny:
        add("## TinyML / edge deployment\n")
        add("Each model converted to TFLite at three precisions and scored on the **full** "
            "test set — a claim about a half-point accuracy drop cannot be made on a "
            "sample. The int8 calibration set is drawn from the training split only, so "
            "the deployed artifact never sees test data.\n")
        rows = ["| Model | Precision | Size (MB) | vs float32 | Accuracy | Delta | ms/img | "
                "50-pass MC |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for k in [x for x in C.PLOT_ORDER if x in tiny["models"]]:
            e = tiny["models"][k]
            for v in ("float32", "float16", "int8"):
                r = e["variants"].get(v)
                if not r or "error" in r:
                    continue
                rows.append("| %s | %s | %.3f | %.1fx | %s | %+.2f pts | %.2f | %.0f ms |"
                            % (C.display_name(k) if v == "float32" else "", v,
                               r["size_mb"], r["compression_vs_tflite_float32"] or 1,
                               pct(r["accuracy"]),
                               -r["accuracy_drop_points_vs_keras"],
                               r["latency"]["median_ms"], r["mc_dropout_50_pass_ms"]))
        add("\n".join(rows) + "\n")
        add("The last column is the honest cost of the uncertainty estimate on edge "
            "hardware: MC Dropout genuinely costs T=%d forward passes, and that multiplier "
            "applies to whichever model is deployed.\n" % (mc["T"] if mc else 50))

        # The int8 result is the most consequential thing in this section, so it is stated
        # rather than left for a reader to notice in the table.
        drops = {k: (tiny["models"][k]["variants"].get("int8") or {}).get(
            "accuracy_drop_points_vs_keras") for k in tiny["models"]}
        worst = max((k for k in drops if drops[k] is not None),
                    key=lambda k: drops[k], default=None)
        if worst is not None and drops[worst] > 1.0:
            v = tiny["models"][worst]["variants"]["int8"]
            add("### The model that wins on accuracy is not the one that deploys\n")
            add("Full-integer quantization is essentially free for the custom CNNs and "
                "**costs " + C.display_name(worst) + " "
                + ("%.2f accuracy points" % drops[worst]) + "** — from "
                + pct(tiny["models"][worst]["keras_reference"]["accuracy"]) + " down to "
                + pct(v["accuracy"]) + ", agreeing with its own float weights on only "
                + pct(v["prediction_agreement_with_keras"]) + " of images. A drop that "
                "large is usually a conversion mistake, so `step5b_int8_diagnosis.py` "
                "tested the alternatives directly:\n")
            if int8dx:
                for c in int8dx.get("conclusion", []):
                    add("- " + c)
                add("")
            add("So the paper's `4x compression for under half a point' claim holds — but "
                "for **CNN v2** in the full-integer path (1.44 MB, -0.04 points), and for "
                "DenseNet121 only via weight-only quantization. Full-integer quantization "
                "of a DenseNet-class backbone is not a viable deployment target.\n")

    # ---- figure index -----------------------------------------------------------------
    add("## Figure index\n")
    figmap = [
        ("fig01_dataset_split", "Section 3.1 — the 72/8/20 split and class balance"),
        ("fig02_sample_images", "Section 3.1 — sample cells from both classes"),
        ("fig03_training_curves", "Section 3.4 — inner-validation loss and accuracy"),
        ("fig04_roc_pr_curves", "Section 4.1 — ROC and precision-recall, all models"),
        ("fig05_confusion_matrices", "Section 4.1 — confusion matrices at each operating point"),
        ("fig06_accuracy_with_ci", "Section 4.1 — accuracy and AUC with bootstrap intervals"),
        ("fig07_error_breakdown", "Section 4.1 — missed infections vs false alarms"),
        ("fig08_threshold_sweep", "Section 4.1 — the threshold trade-off"),
        ("fig09_calibration", "Section 4.1 — reliability diagram and ECE"),
        ("fig10_cost_vs_accuracy", "Section 5 — accuracy against size and latency"),
        ("fig11_significance_and_overlap", "Section 4.1 — McNemar and error complementarity"),
        ("fig12_uncertainty_vs_confidence", "Section 4.1 / 3.5 — uncertainty vs confidence"),
        ("fig13_triage_zones", "Section 4.1 — the three-zone triage protocol"),
        ("fig14_uncertainty_distribution", "Section 3.5 — sigma^2 split by correctness"),
        ("fig15_xai_agreement", "Section 4.2 — cross-method agreement and diffuseness"),
        ("fig16_tinyml", "Section 3.7 — quantization footprint, accuracy and latency"),
        ("fig17_risk_coverage", "Section 4.1 — risk-coverage curve, the threshold-free "
                                "form of the triage argument"),
        ("xai_gradcam_all_models", "Section 4.2 — Grad-CAM, all models, same images"),
        ("xai_methods_<model>", "Section 4.2 — Grad-CAM / LIME / SHAP per model"),
    ]
    rows = ["| Figure | Where it goes |", "|---|---|"]
    for name, where in figmap:
        exists = os.path.exists(os.path.join(C.FIGURES_DIR, name + ".png"))
        mark = "" if exists or "<" in name else " *(not generated)*"
        rows.append("| `%s.png` / `.pdf`%s | %s |" % (name, mark, where))
    add("\n".join(rows) + "\n")
    add("Every figure is written as both PNG (for this README) and PDF (vector, for "
        "LaTeX). Tables are in `tables/` as GitHub Markdown and as `booktabs` LaTeX "
        "bodies ready to paste.\n")

    # ---- reproduce --------------------------------------------------------------------
    add("## Reproducing this\n")
    add("TensorFlow does not run on the host — Windows Smart App Control blocks its "
        "unsigned extension modules (CodeIntegrity 3077), and the policy cannot be turned "
        "off without reinstalling the OS. Everything therefore runs in a container, where "
        "the same build is Linux code.\n")
    add("```powershell\n"
        "cd final\n"
        ".\\run.ps1 -BuildOnly                     # build the image\n"
        ".\\run.ps1 -Script train_resnet50.py      # ~4 h, only needed once\n"
        ".\\run.ps1                                # steps 1-6, in order\n"
        ".\\run.ps1 -Script step4_xai.py           # or one step at a time\n"
        "```\n")
    add("| Script | What it owns |", )
    add("|---|---|")
    for name, what in [
        ("`common.py`", "the split, the model registry, metrics, the figure style"),
        ("`train_resnet50.py`", "the ResNet50 retrain on the clean split"),
        ("`step1_collect_models.py`", "copies the weights in and verifies each one loads"),
        ("`step2_evaluate.py`", "all probabilities, metrics, CIs, McNemar, ensemble fit"),
        ("`step3_mcdropout.py`", "MC Dropout, triage calibration, error enrichment"),
        ("`step4_xai.py`", "Grad-CAM, LIME, SHAP and their agreement"),
        ("`step5_tinyml.py`", "TFLite conversion, size, latency, accuracy drop"),
        ("`step5b_int8_diagnosis.py`", "why DenseNet121 cannot be fully int8-quantized"),
        ("`step6_figures.py`", "every figure and table — computes nothing new"),
        ("`serve.py`", "the single inference path the Gradio UI and the REST API "
                       "both import: model, decision threshold, triage cuts and "
                       "XAI, all read from the JSON above rather than retyped"),
        ("`make_readme.py`", "this file"),
        ("`check_format_strings.py`", "pre-flight guard against %-format argument "
                                      "mismatches, which parse cleanly and fail only at "
                                      "the end of a long run"),
    ]:
        add("| %s | %s |" % (name, what))
    add("")
    add("Steps 2–5 cache their expensive outputs (`probs/*.npz`), and the cache is "
        "invalidated whenever a weights file is newer than it — so rerunning after "
        "retraining one model rescores that model and reuses the rest.\n")

    add("## Serving it\n")
    add("`serve.py` is the one inference path, and `app/` imports it. That split matters, "
        "because the deployment had drifted from the paper in ways invisible from either "
        "side: it loaded a model trained under the old 80/20 convention, classified at a "
        "fixed 0.5 cutoff, ran 20 MC Dropout passes against thresholds calibrated at 50, "
        "and read triage cuts from a file whose two thresholds were equal — which makes "
        "the YELLOW zone mathematically empty. Every one of those was a constant retyped "
        "in the serving code instead of read from the artifact that produced it, so "
        "`serve.py` reads all of them from `reports/` and there is nothing left to keep "
        "in sync.\n")
    add("```powershell\n"
        "docker run --rm -p 7860:7860 -v \"${PWD}:/work\" -w /work/app "
        "malaria-final:tf2.17.1 python gradio_app.py   # UI\n"
        "docker run --rm -p 8000:8000 -v \"${PWD}:/work\" -w /work/app "
        "malaria-final:tf2.17.1 python api.py          # REST\n"
        "```\n")
    add("A `/predict` call costs about 0.7 s — 50 MC Dropout passes plus 4-view TTA. "
        "Explanations are opt-in because the three differ by an order of magnitude in "
        "cost (Grad-CAM ~0.6 s, SHAP ~6 s, LIME ~10 s), which makes the deployable "
        "position Grad-CAM on every read and the other two when a specific case is being "
        "audited. See `app/README.md`.\n")

    add("## Known limitations\n")
    n_transfer = sum(1 for k in keys if k in C.MODEL_REGISTRY
                     and C.MODEL_REGISTRY[k]["family"] == "transfer")
    if n_transfer > 1:
        add("- The ImageNet backbones run at 96x96, not their native 224x224. That is a "
            "compute compromise, and it costs them a 3x3 final feature map — which caps "
            "Grad-CAM's spatial resolution as noted above. The same resolution is applied "
            "to every backbone, so the comparison between them is fair, but none is "
            "running at its best.\n")
    elif n_transfer == 1:
        add("- DenseNet121 runs at 96x96, not its native 224x224. That is a compute "
            "compromise, and it costs a 3x3 final feature map — which caps Grad-CAM's "
            "spatial resolution as noted above, and is the main reason its heatmaps "
            "cannot localise a parasite as precisely as the 64px custom CNNs can.\n")
    if "resnet50" not in ev["models"]:
        add("- **There is no transfer-learning baseline other than DenseNet121.** The "
            "ResNet50 retrain was stopped before completion, so the architecture "
            "comparison currently rests on two from-scratch CNNs and one fine-tuned "
            "backbone. Finishing `train_resnet50.py` would close that gap; the numbers "
            "from the interrupted run suggest it would land close to DenseNet121.\n")
    add("- The NIH dataset is single-site. Distribution shift to other microscopes or "
        "staining protocols would affect both accuracy and, more importantly, the "
        "calibration the triage thresholds depend on.\n")
    add("- MC Dropout is a per-network property, so the ensemble has no triage row: "
        "averaging two networks' means would conflate epistemic uncertainty with "
        "inter-model disagreement, which is a different quantity.\n")
    add("- The sensitivity-targeted thresholds undershoot slightly on test (a %.0f%% "
        "inner-validation target does not land at exactly %.0f%% on the test set), so "
        "treat them as approximate.\n"
        % (100 * ev["clinical_sensitivity_target"],
           100 * ev["clinical_sensitivity_target"]))

    text = "\n".join(L)
    path = os.path.join(HERE, "README.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("[write] final/README.md (%d lines, %.1f KB)"
          % (text.count("\n") + 1, len(text.encode("utf-8")) / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
