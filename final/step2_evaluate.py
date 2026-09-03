"""
Step 2 -- score every model on the held-out test set, once, and cache the probabilities.

The discipline this script exists to enforce: **every choice is made on inner_val, and the
test set is touched exactly once, at the end.** That includes the decision threshold, the
ensemble weight, and which operating point is recommended. Earlier experiments in this
repo trained on 80% and used the same 20% for early stopping, checkpoint selection AND
final reporting, which inflates the reported number by roughly a point and a half; the
whole reason the 72/8/20 split exists is to make that impossible here.

What gets computed, per model:

  * probabilities on inner_val and test under all four dihedral views, cached to
    probs/*.npz so steps 3-6 never re-run inference (a full TTA pass over both splits is
    the most expensive thing in the pipeline);
  * plain (single-view) and TTA-averaged metrics at the default 0.5 cutoff;
  * several operating points, each with its threshold fitted on inner_val only -- the
    default 0.5, an accuracy-optimal grid search, and a sweep of sensitivity targets;
  * bootstrap 95% confidence intervals on accuracy and ROC-AUC.

And across models: the ensemble weight search, and an all-pairs exact McNemar table.

Two operating points are reported rather than one, and the reason is a finding rather
than hedging. Tuning the threshold for accuracy can produce a clinical regression --
accuracy improves while missed infections go UP -- because an accuracy objective prices a
missed infection and a false alarm identically, and in screening they are not. But a
sensitivity-targeted threshold is equally wrong as the basis for comparing models, because
the cost of reaching a given sensitivity is itself a function of how good the model is:
the weakest model here has to give up more than two accuracy points to reach 98%
sensitivity, and quoting that as its accuracy would compare models on how expensive their
sensitivity is rather than on how well they classify. So the accuracy comparison uses the
accuracy-tuned point and the clinical discussion uses the sensitivity-targeted one, and
both are computed for every model.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np

# Sensitivity targets swept on inner_val, then carried to test. 0.98 is the one reported
# as the clinical operating point: it is argued from the screening use case rather than
# from the test accuracy it happens to produce.
SENS_TARGETS = (0.95, 0.97, 0.98, 0.99, 0.995)
HEADLINE_SENS = 0.98

# Ensemble weight grid: weight on the FIRST member (CNN v2), remainder on DenseNet121.
WEIGHT_GRID = np.round(np.arange(0.0, 1.001, 0.05), 3)


def probs_path(key):
    return os.path.join(C.PROBS_DIR, "%s_probs.npz" % key)


def score_model(key, dfs, force=False):
    """Return {'inner_val': (4,N), 'test': (4,N)} view-wise probabilities, cached on disk.

    The cache is invalidated when the weights file is newer than it. That is not a
    convenience: a ModelCheckpoint callback rewrites its target file every time validation
    loss improves, so running this script while a model is still training caches the
    probabilities of a half-trained network -- and a later rerun would silently reuse them
    and report an intermediate checkpoint's numbers as final.
    """
    spec = C.MODEL_REGISTRY[key]
    model_path = os.path.join(C.MODELS_DIR, spec["file"])
    path = probs_path(key)
    if os.path.exists(path) and not force:
        if os.path.getmtime(path) >= os.path.getmtime(model_path):
            z = np.load(path)
            print("[cache] %-12s reusing %s" % (key, os.path.relpath(path, HERE)))
            return {"inner_val": z["inner_val"], "test": z["test"]}
        print("[stale] %-12s weights are newer than the cached probabilities -- rescoring"
              % key)

    model = C.load_model(key)
    out = {}
    for split_name, df in dfs.items():
        t0 = time.time()
        views = C.predict_all_views(model, df, spec["img_size"], spec["prep"])
        out[split_name] = views
        print("[pred]  %-12s %-9s %d images x 4 views in %.1f s"
              % (key, split_name, views.shape[1], time.time() - t0), flush=True)

    np.savez_compressed(path, inner_val=out["inner_val"], test=out["test"])
    print("[write] %s" % os.path.relpath(path, HERE))

    import tensorflow as tf
    del model
    tf.keras.backend.clear_session()
    return out


def operating_points(y_val, p_val, y_test, p_test):
    """Fit thresholds on inner_val, then apply each one to test.

    Every threshold here is a function of `p_val` alone. `p_test` is only ever evaluated
    at a threshold that was already decided.
    """
    points = {}

    points["default"] = {
        "how": "fixed at 0.5, no fitting",
        "threshold": 0.5,
        "inner_val": C.metrics_at(y_val, p_val, 0.5),
        "test": C.metrics_at(y_test, p_test, 0.5),
    }

    thr_acc, acc_val = C.best_threshold(y_val, p_val)
    points["accuracy_tuned"] = {
        "how": "accuracy grid search on inner_val (0.05..0.95 step 0.01)",
        "threshold": thr_acc,
        "inner_val_accuracy_at_fit": acc_val,
        "inner_val": C.metrics_at(y_val, p_val, thr_acc),
        "test": C.metrics_at(y_test, p_test, thr_acc),
    }

    sens_points = {}
    for target in SENS_TARGETS:
        thr = C.threshold_for_sensitivity(y_val, p_val, target)
        sens_points["sens_%g" % target] = {
            "how": "inner_val quantile giving %.1f%% Parasitized sensitivity" % (target * 100),
            "target_sensitivity": float(target),
            "threshold": thr,
            "inner_val": C.metrics_at(y_val, p_val, thr),
            "test": C.metrics_at(y_test, p_test, thr),
        }
    points["sensitivity_targets"] = sens_points

    # Two operating points are reported, and which is which matters.
    #
    # `headline` is the accuracy-tuned threshold, and it is what the comparison tables and
    # figures use. A sensitivity-targeted threshold is the wrong basis for a like-for-like
    # accuracy comparison: reaching 98% sensitivity costs a weak model far more specificity
    # than a strong one, so CNN v1 has to drop to ~92.7% accuracy (95 missed, 308 false
    # alarms) to get there. Quoting that as its accuracy would understate a model that
    # scores 94.9% at its own best threshold, and would compare models on how expensive
    # their sensitivity is rather than on how well they classify.
    #
    # `clinical` is the sensitivity-targeted point, reported alongside because for a
    # screening deployment it is the operationally relevant one -- there, buying
    # sensitivity with specificity is the whole intent rather than a distortion.
    points["headline"] = dict(points["accuracy_tuned"])
    points["headline"]["role"] = ("reported operating point for the accuracy comparison; "
                                  "threshold fitted on inner_val by grid search")
    points["clinical"] = dict(sens_points["sens_%g" % HEADLINE_SENS])
    points["clinical"]["role"] = ("screening operating point: %.0f%% Parasitized "
                                  "sensitivity targeted on inner_val"
                                  % (100 * HEADLINE_SENS))
    return points


def main():
    C.configure_threads()
    C.banner("Step 2 -- held-out evaluation of every model")

    splits = C.load_splits()
    y_val = np.array(splits["inner_val"]["labels"])
    y_test = np.array(splits["test"]["labels"])
    dfs = {"inner_val": C.as_dataframe(splits["inner_val"]),
           "test": C.as_dataframe(splits["test"])}
    print("[info] inner_val %d (fitting)  |  test %d (scored once)" % (len(y_val), len(y_test)))

    available = [k for k in C.MODEL_REGISTRY
                 if os.path.exists(os.path.join(C.MODELS_DIR, C.MODEL_REGISTRY[k]["file"]))]
    skipped = [k for k in C.MODEL_REGISTRY if k not in available]
    if skipped:
        print("[warn] not on disk, skipping: %s" % ", ".join(skipped))

    # ---- inference ---------------------------------------------------------------------
    views = {}
    for key in available:
        views[key] = score_model(key, dfs)

    # Row 0 of the view stack is the identity transform, i.e. ordinary single-pass
    # inference; the mean over all four rows is the TTA prediction.
    plain = {k: {s: v[s][0] for s in ("inner_val", "test")} for k, v in views.items()}
    tta = {k: {s: v[s].mean(axis=0) for s in ("inner_val", "test")} for k, v in views.items()}

    # ---- ensemble ----------------------------------------------------------------------
    # Weight fitted on inner_val TTA probabilities. Both members must be present; if one is
    # missing the ensemble is simply not reported rather than silently redefined.
    ens_members = C.ENSEMBLE["members"]
    ensemble_report = None
    if all(m in tta for m in ens_members):
        a, b = ens_members
        from sklearn.metrics import accuracy_score, roc_auc_score
        search = []
        for w in WEIGHT_GRID:
            pv = w * tta[a]["inner_val"] + (1 - w) * tta[b]["inner_val"]
            thr, acc = C.best_threshold(y_val, pv)
            search.append({"weight_%s" % a: float(w), "weight_%s" % b: float(1 - w),
                           "inner_val_best_threshold": thr,
                           "inner_val_accuracy": acc,
                           "inner_val_roc_auc": float(roc_auc_score(y_val, pv))})
        best = max(search, key=lambda r: r["inner_val_accuracy"])
        w_best = best["weight_%s" % a]
        print("\n[ens]   weight search on inner_val -> w(%s)=%.2f w(%s)=%.2f  "
              "(inner_val acc %.4f)" % (a, w_best, b, 1 - w_best, best["inner_val_accuracy"]))

        tta["ensemble"] = {s: w_best * tta[a][s] + (1 - w_best) * tta[b][s]
                           for s in ("inner_val", "test")}
        plain["ensemble"] = {s: w_best * plain[a][s] + (1 - w_best) * plain[b][s]
                             for s in ("inner_val", "test")}
        ensemble_report = {
            "members": ens_members,
            "weights": {a: float(w_best), b: float(1 - w_best)},
            "weight_fitted_on": "inner_val (TTA probabilities), accuracy objective",
            "weight_search": search,
        }
        np.savez_compressed(probs_path("ensemble"),
                            inner_val=np.stack([tta["ensemble"]["inner_val"]]),
                            test=np.stack([tta["ensemble"]["test"]]))

    # ---- per-model metrics -------------------------------------------------------------
    results = {}
    order = [k for k in C.PLOT_ORDER if k in tta]
    for key in order:
        is_ens = key == "ensemble"
        spec = None if is_ens else C.MODEL_REGISTRY[key]
        entry = {
            "label": C.ENSEMBLE["label"] if is_ens else spec["label"],
            "short": C.display_name(key),
            "family": "ensemble" if is_ens else spec["family"],
            "img_size": None if is_ens else spec["img_size"],
            "preprocessing": "per-member" if is_ens else spec["prep"],
            "eval": "clean (inner_val fitted every choice; test scored once)",
            "n_test": int(len(y_test)),
        }
        # Single-view vs TTA, both at 0.5, so the paper can state what TTA actually bought.
        entry["plain_at_0.5"] = {"test": C.metrics_at(y_test, plain[key]["test"], 0.5)}
        entry["tta_at_0.5"] = {"test": C.metrics_at(y_test, tta[key]["test"], 0.5)}
        entry["tta_gain_accuracy_points"] = round(
            100 * (entry["tta_at_0.5"]["test"]["accuracy"]
                   - entry["plain_at_0.5"]["test"]["accuracy"]), 4)

        entry["operating_points"] = operating_points(
            y_val, tta[key]["inner_val"], y_test, tta[key]["test"])

        head_thr = entry["operating_points"]["headline"]["threshold"]
        clin_thr = entry["operating_points"]["clinical"]["threshold"]
        entry["ci_at_0.5"] = C.bootstrap_ci(y_test, tta[key]["test"], 0.5)
        entry["ci_at_headline"] = C.bootstrap_ci(y_test, tta[key]["test"], head_thr)
        entry["ci_at_clinical"] = C.bootstrap_ci(y_test, tta[key]["test"], clin_thr)

        ece, bins = C.expected_calibration_error(y_test, tta[key]["test"])
        entry["calibration"] = {
            "ece_10bin": ece,
            "brier": C.brier_score(y_test, tta[key]["test"]),
            "bins": bins,
            "note": ("10 equal-width top-label confidence bins on TTA probabilities. "
                     "Comparable across the rows of this table because every row uses "
                     "this same scheme; NOT comparable to an ECE computed after MC "
                     "Dropout averaging or under a different binning."),
        }
        # Probability sharpness -- how much mass sits at the extremes. Relevant because a
        # model that is peaked at 0/1 has little headroom for threshold tuning.
        p = tta[key]["test"]
        entry["probability_spread"] = {
            "extreme_below_0.1_or_above_0.9": float(np.mean((p < 0.1) | (p > 0.9))),
            "middle_0.2_to_0.8": float(np.mean((p >= 0.2) & (p <= 0.8))),
        }

        if not is_ens:
            import tensorflow as tf
            m = C.load_model(key)
            entry["params"] = int(m.count_params())
            del m
            tf.keras.backend.clear_session()

        results[key] = entry
        t = entry["tta_at_0.5"]["test"]
        h = entry["operating_points"]["headline"]["test"]
        print("\n[test]  %-12s  TTA@0.5  acc %.4f  auc %.4f  missed %3d  false %3d"
              % (key, t["accuracy"], t["roc_auc"], t["missed_infections"], t["false_alarms"]))
        print("        %-12s  @%.3f    acc %.4f  sens %.4f  missed %3d  false %3d"
              % ("", h["threshold"], h["accuracy"], h["sensitivity"],
                 h["missed_infections"], h["false_alarms"]))

    # ---- pairwise significance ---------------------------------------------------------
    # At 0.5 for both members, so the test compares the models rather than the thresholds.
    pairs = {}
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            r = C.mcnemar(y_test, tta[a]["test"], tta[b]["test"])
            pairs["%s_vs_%s" % (a, b)] = r
            print("[mcnemar] %-14s vs %-14s  %3d/%3d  p=%.4f%s"
                  % (a, b, r["a_wins"], r["b_wins"], r["p_value"],
                     "  *" if r["significant_at_05"] else ""))
    # Error overlap: how much of the ensemble's advantage is complementarity rather than
    # one member simply being better.
    disagreement = {}
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            ea = (tta[a]["test"] >= 0.5).astype(int) != y_test
            eb = (tta[b]["test"] >= 0.5).astype(int) != y_test
            inter, union = int(np.sum(ea & eb)), int(np.sum(ea | eb))
            disagreement["%s_vs_%s" % (a, b)] = {
                "errors_a": int(ea.sum()), "errors_b": int(eb.sum()),
                "shared_errors": inter, "union_errors": union,
                "jaccard": float(inter / union) if union else 0.0,
            }

    report = {
        "split": {"train": C.EXPECTED_COUNTS["train"],
                  "inner_val": C.EXPECTED_COUNTS["inner_val"],
                  "test": C.EXPECTED_COUNTS["test"],
                  "ratio": "72 / 8 / 20", "balanced": "50/50 in every split"},
        "protocol": ("thresholds and ensemble weight fitted on inner_val only; the 5,510 "
                     "test images were scored once and influenced no choice"),
        "tta_views": list(C.TTA_VIEWS),
        "headline_operating_point": ("accuracy-tuned on inner_val; used by the "
                                     "comparison tables and figures"),
        "clinical_sensitivity_target": HEADLINE_SENS,
        "models": results,
        "ensemble": ensemble_report,
        "mcnemar": pairs,
        "error_overlap": disagreement,
    }
    C.save_json(report, "evaluation.json")
    print("\n[done] step 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
