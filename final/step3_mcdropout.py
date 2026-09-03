"""
Step 3 -- MC Dropout epistemic uncertainty and the three-zone clinical triage protocol.

Standard inference switches Dropout off. Keeping it on and pushing the same image through
the network T times turns the network into an approximate Bayesian model (Gal and
Ghahramani, 2016): each pass samples a different thinned sub-network, and the spread of
their outputs estimates epistemic uncertainty -- the model's uncertainty about its own
weights, which is what "this image is unlike what I was trained on" looks like, as opposed
to aleatoric noise inherent in the image.

    y_bar = (1/T) sum_t y_hat_t          sigma^2 = (1/T) sum_t (y_hat_t - y_bar)^2

T = 50, implemented as `model(x, training=True)` in a loop.

Two things the earlier version of this analysis got wrong, both fixed here:

1. **BatchNorm must not be sampled.** `training=True` puts BatchNormalization into batch
   statistics mode as well as Dropout into sampling mode. That makes the prediction depend
   on which other images happen to share the batch, so the measured variance is partly an
   artifact of batching rather than epistemic uncertainty -- and it changes the mean
   prediction too. Here every BatchNormalization layer is pinned to inference mode and
   only Dropout is left stochastic, so sigma^2 measures what it claims to.

2. **Thresholds are fitted on inner_val, not on the set they are reported against.** The
   earlier run calibrated tau_low and tau_high on the same 20% holdout it then quoted the
   zone accuracies for, which biases them optimistically -- a limitation the paper
   currently has to disclose. With a three-way split available there is no reason to
   accept that: both thresholds come from inner_val and the zone table is computed on the
   untouched test set.

The triage protocol maps sigma^2 to three zones:

    GREEN  (sigma^2 < tau_low)               auto-report
    YELLOW (tau_low <= sigma^2 < tau_high)   flag for a second opinion
    RED    (sigma^2 >= tau_high)             refer for expert microscopy

Both thresholds are quantiles of the inner_val variance distribution, set by a review
budget rather than by an accuracy target -- see the constants below for the evidence that
decided this, which is that the accuracy-targeted version measurably fails to generalise.

The number that justifies the protocol is not the GREEN accuracy on its own -- it is the
error enrichment: what fraction of all the model's mistakes are captured by the small
fraction of cases sent to a human. The threshold-free version of the same argument, the
risk-coverage curve, is computed alongside so a reader can pick a different budget without
rerunning anything.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np

T_PASSES = 50
MC_BATCH = 256

# --- How the two thresholds are chosen -------------------------------------------------
#
# The protocol is stated as a REVIEW BUDGET, not as an accuracy target, and that choice is
# deliberate. Calibrating tau_low as "the loosest cut whose GREEN zone still reaches 97%
# accuracy on inner-validation" was tried first and does not survive an honest split: it
# lands the threshold exactly on the accuracy boundary, so the inner-val-to-test
# generalisation gap pushes GREEN straight through it. On CNN v1 it produced a GREEN zone
# covering 98.7% of the test set at 95.4% accuracy -- missing the target it was calibrated
# for, and leaving so little in YELLOW and RED that the protocol caught only 9% of the
# model's errors. An accuracy-targeted threshold is fragile precisely because it is fitted
# at the point where it is about to fail.
#
# A budget is the more robust quantity and also the more useful one. A laboratory plans
# around how many slides a human can re-read per day, not around a target accuracy it
# cannot observe at run time. Quantiles of the variance distribution also transfer between
# splits far better than accuracy targets do, and they make the three zones non-empty by
# construction rather than by a guard bolted on afterwards.
#
# So: flag the most uncertain REVIEW_BUDGET of cases, with the worst RED_SHARE of them
# going to expert microscopy and the remainder to a second opinion. GREEN accuracy is then
# a RESULT that gets reported, not an input that gets fitted.
REVIEW_BUDGET = 0.10      # fraction of cases routed to a human at all (YELLOW + RED)
RED_SHARE = 0.03          # of the whole set, the fraction sent to expert microscopy

# The accuracy-targeted scheme is still computed and reported alongside, because the
# comparison between the two is itself a finding.
GREEN_TARGET_ACC = 0.97


def split_at_first_dropout(model):
    """Split the network into a deterministic trunk and a stochastic tail, or return None.

    MC Dropout costs T forward passes of the *whole* network only if the whole network is
    stochastic. It usually is not. Both transfer models here carry Dropout exclusively in
    the classification head bolted on after global pooling -- the ImageNet backbone
    contains none -- so everything up to that head produces the identical tensor on all T
    passes. Recomputing 7.3 M (DenseNet121) or 24 M (ResNet50) parameters of convolution
    fifty times to get fifty copies of the same 1024-vector is the difference between this
    step taking minutes and taking hours.

    This is an exact restructuring, not an approximation: the trunk is deterministic
    (BatchNorm is pinned to inference mode by the caller), so caching its output and
    resampling only the tail gives the same distribution as replaying the full network.
    The equality is asserted numerically before the fast path is used.

    Returns (trunk_model, tail_model) or None when the split does not apply -- which is the
    case for the two custom CNNs, whose Dropout layers sit between convolutional blocks.
    """
    import tensorflow as tf

    layers = model.layers
    first_drop = next((i for i, l in enumerate(layers)
                       if isinstance(l, tf.keras.layers.Dropout)), None)
    if first_drop is None or first_drop == 0:
        return None

    # The tail must be a straight chain -- one input, one inbound node each -- for it to be
    # rebuildable by simply applying the layers in order. A branching tail (a residual
    # shortcut crossing the split, say) is not, so the split is refused rather than
    # rebuilt wrongly.
    tail = layers[first_drop:]
    for l in tail:
        try:
            inbound = l.input
        except Exception:                                    # noqa: BLE001
            return None
        if isinstance(inbound, (list, tuple)):
            return None

    split_layer = layers[first_drop - 1]
    try:
        feat = split_layer.output
    except Exception:                                        # noqa: BLE001
        return None
    if isinstance(feat, (list, tuple)) or len(feat.shape) != 2:
        # Only a flat feature vector is worth caching; a split mid-convolution would make
        # the cached tensor larger than the images it came from.
        return None

    trunk = tf.keras.models.Model(model.inputs, feat, name="trunk")
    tail_in = tf.keras.layers.Input(shape=feat.shape[1:], name="tail_input")
    x = tail_in
    for l in tail:
        x = l(x)
    tail_model = tf.keras.models.Model(tail_in, x, name="tail")
    return trunk, tail_model


def mc_dropout_predict(model, df, img_size, prep, T=T_PASSES, seed=C.SEED):
    """Return (T, N) probabilities from T stochastic passes with only Dropout active.

    The images are materialised once and reused across passes: re-running the generator
    per pass would decode 27,550 PNGs fifty times over for no benefit, since the input is
    deterministic and only the network is stochastic.
    """
    import tensorflow as tf

    # Pin BatchNorm to inference mode. Without this, `training=True` also switches BN to
    # batch statistics, and the variance being measured would partly reflect batch
    # composition rather than epistemic uncertainty.
    n_bn = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            n_bn += 1

    n_drop = sum(1 for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout))
    print("        %d Dropout layers sampled, %d BatchNorm layers pinned to inference"
          % (n_drop, n_bn), flush=True)
    assert n_drop > 0, "no Dropout layers -- MC Dropout is not defined for this model"

    gen = C.flow(df, img_size, prep, batch=MC_BATCH)
    n = gen.samples
    steps = len(gen)

    split = split_at_first_dropout(model)
    if split is not None:
        trunk, tail = split
        # Verify the restructuring before trusting it. With Dropout off, trunk->tail must
        # reproduce the original network exactly; if it does not, the split misread the
        # graph and the fast path is abandoned rather than silently reporting a different
        # model's uncertainty.
        probe, _ = gen[0]
        probe = probe[:8]
        direct = np.asarray(model(probe, training=False)).reshape(-1)
        viaslit = np.asarray(tail(trunk(probe, training=False), training=False)).reshape(-1)
        if not np.allclose(direct, viaslit, atol=1e-5):
            print("        split verification failed (max diff %.2e) -- using the full "
                  "network" % float(np.abs(direct - viaslit).max()), flush=True)
            split = None
        else:
            print("        deterministic trunk cached (%s -> %d features); only the "
                  "stochastic head runs %d times"
                  % (trunk.output.shape[1:], int(trunk.output.shape[-1]), T), flush=True)

    # ONE compiled forward pass, called T times -- not a tf.function containing a
    # T-iteration Python loop. The latter looks equivalent and is not: a Python loop
    # inside tf.function is unrolled at trace time, so the graph would hold fifty copies
    # of the network, which takes minutes to trace and gigabytes to hold. Compiling a
    # single pass keeps the graph the size of the model while still removing the per-call
    # eager dispatch overhead, which is the part that costs when it is paid 50 times per
    # batch.
    #
    # Dropout uses stateful random ops, so each call to the same compiled graph draws a
    # fresh mask -- the passes are independent samples, which is what MC Dropout needs.
    if split is not None:
        trunk, tail = split

        @tf.function(reduce_retracing=True)
        def trunk_pass(xb):
            return trunk(xb, training=False)

        @tf.function(reduce_retracing=True)
        def one_pass(feat):
            return tf.reshape(tail(feat, training=True), [-1])
    else:
        @tf.function(reduce_retracing=True)
        def one_pass(xb):
            return tf.reshape(model(xb, training=True), [-1])

    tf.random.set_seed(seed)
    out = np.empty((T, n), dtype=np.float32)
    cursor = 0
    t_start = time.time()
    for step in range(steps):
        xb, _ = gen[step]
        b = xb.shape[0]
        xt = tf.convert_to_tensor(xb, tf.float32)
        stochastic_input = trunk_pass(xt) if split is not None else xt
        for t in range(T):
            out[t, cursor:cursor + b] = one_pass(stochastic_input).numpy()
        cursor += b
        if step % 5 == 0 or step == steps - 1:
            rate = cursor / max(time.time() - t_start, 1e-9)
            print("        batch %d/%d (%d/%d images, %.0f img/s, eta %.0f s)"
                  % (step + 1, steps, cursor, n, rate, (n - cursor) / max(rate, 1e-9)),
                  flush=True)
    assert cursor == n, "generator produced %d of %d images" % (cursor, n)
    info = {"trunk_cached": split is not None,
            "dropout_layers_sampled": n_drop,
            "batchnorm_layers_pinned": n_bn}
    return out, info


def calibrate_thresholds(y_val, mean_val, var_val):
    """Pick tau_low and tau_high from the inner_val variance distribution.

    Budget-based: the cuts are the (1 - REVIEW_BUDGET) and (1 - RED_SHARE) quantiles, so
    the protocol commits to reviewing a fixed share of cases and the zone accuracies come
    out as measurements. See the constants at the top for why this beats fitting a
    threshold to an accuracy target.

    The accuracy-targeted alternative is computed too and returned under
    `accuracy_targeted_variant`, so the paper can show what it would have given.
    """
    correct = (mean_val >= 0.5).astype(int) == y_val

    tau_low = float(np.quantile(var_val, 1.0 - REVIEW_BUDGET))
    tau_high = float(np.quantile(var_val, 1.0 - RED_SHARE))

    green = var_val < tau_low
    out = {
        "scheme": "review-budget quantiles of the inner_val sigma^2 distribution",
        "tau_low": tau_low,
        "tau_high": tau_high,
        "review_budget": REVIEW_BUDGET,
        "red_share": RED_SHARE,
        "fitted_on": "inner_val",
        "inner_val_green_fraction": float(green.mean()),
        "inner_val_green_accuracy": float(correct[green].mean()) if green.any() else None,
        "inner_val_overall_accuracy": float(correct.mean()),
    }

    # --- the alternative, for comparison ---
    grid = np.unique(np.quantile(var_val, np.linspace(0.50, 0.999, 300)))
    alt_tau, alt_acc, alt_frac = None, None, None
    for t in grid:                      # ascending: keep the last one that still passes
        m = var_val < t
        if m.sum() < 50:
            continue
        acc = float(correct[m].mean())
        if acc >= GREEN_TARGET_ACC:
            alt_tau, alt_acc, alt_frac = float(t), acc, float(m.mean())
    out["accuracy_targeted_variant"] = {
        "green_target_accuracy": GREEN_TARGET_ACC,
        "tau_low": alt_tau,
        "inner_val_green_fraction": alt_frac,
        "inner_val_green_accuracy": alt_acc,
        "note": ("the loosest inner_val cut still meeting the accuracy target; reported "
                 "for comparison only. It sits on the accuracy boundary by construction, "
                 "so the inner_val-to-test gap pushes the realised GREEN accuracy below "
                 "the target -- which is why the budget scheme above is used instead."),
    }
    return out


def risk_coverage(y, mean, var, n_points=60):
    """Accuracy of the auto-reported population as a function of how much is auto-reported.

    The threshold-free version of the whole triage argument: if uncertainty carries no
    information about error, this curve is flat at the base accuracy. Any downward slope
    to the right is the protocol's headroom, and it lets a reader pick a different review
    budget than the one chosen here without re-running anything.
    """
    correct = ((mean >= 0.5).astype(int) == y).astype(float)
    order = np.argsort(var)                      # most confident first
    ranked = correct[order]
    cum = np.cumsum(ranked)
    coverages = np.linspace(0.05, 1.0, n_points)
    out = []
    for c in coverages:
        k = max(int(round(c * len(y))), 1)
        out.append({"coverage": float(k / len(y)),
                    "accuracy": float(cum[k - 1] / k),
                    "n": int(k)})
    return out


def zone_table(y, mean, var, tau_low, tau_high):
    """Per-zone counts, accuracy, mean variance and share of total errors."""
    pred = (mean >= 0.5).astype(int)
    correct = pred == y
    total_errors = int((~correct).sum())
    masks = {
        "GREEN": var < tau_low,
        "YELLOW": (var >= tau_low) & (var < tau_high),
        "RED": var >= tau_high,
    }
    rows = {}
    for zone, m in masks.items():
        n = int(m.sum())
        errs = int((~correct[m]).sum()) if n else 0
        rows[zone] = {
            "count": n,
            "fraction": float(n / len(y)),
            "accuracy": float(correct[m].mean()) if n else None,
            "errors": errs,
            "share_of_all_errors": float(errs / total_errors) if total_errors else 0.0,
            "mean_variance": float(var[m].mean()) if n else None,
            "median_variance": float(np.median(var[m])) if n else None,
            "missed_infections": int(((y == C.PARASITIZED) & (pred == C.UNINFECTED) & m).sum()),
            "false_alarms": int(((y == C.UNINFECTED) & (pred == C.PARASITIZED) & m).sum()),
        }
    flagged = masks["YELLOW"] | masks["RED"]
    frac = float(flagged.mean())
    share = float(int((~correct[flagged]).sum()) / total_errors) if total_errors else 0.0
    rows["_flagged_total"] = {
        "count": int(flagged.sum()),
        "fraction": frac,
        "share_of_all_errors": share,
        # The headline justification for the protocol: sending this fraction of cases to a
        # human catches that share of all errors. Enrichment is the ratio of the two -- 1.0
        # would mean uncertainty carries no information about error.
        "error_enrichment": float(share / frac) if frac else 0.0,
        "accuracy": float(correct[flagged].mean()) if flagged.any() else None,
    }
    rows["_total_errors"] = total_errors
    return rows


def main():
    C.configure_threads()
    import tensorflow as tf

    C.banner("Step 3 -- MC Dropout uncertainty and clinical triage (T=%d)" % T_PASSES)

    splits = C.load_splits()
    y_val = np.array(splits["inner_val"]["labels"])
    y_test = np.array(splits["test"]["labels"])
    df_val = C.as_dataframe(splits["inner_val"])
    df_test = C.as_dataframe(splits["test"])

    report = {
        "T": T_PASSES,
        "method": ("model(x, training=True) x T; BatchNorm pinned to inference mode so "
                   "sigma^2 reflects Dropout sampling only, not batch composition"),
        "protocol": ("tau_low and tau_high fitted on inner_val; zone table computed on the "
                     "untouched test set"),
        "zone_scheme": ("review budget: the most uncertain %.0f%% of cases go to a human, "
                        "the worst %.0f%% of those to expert microscopy; thresholds are "
                        "quantiles of the inner_val sigma^2 distribution"
                        % (100 * REVIEW_BUDGET, 100 * RED_SHARE)),
        "review_budget": REVIEW_BUDGET,
        "red_share": RED_SHARE,
        "green_target_accuracy": GREEN_TARGET_ACC,
        "models": {},
    }

    keys = [k for k in C.PLOT_ORDER
            if k in C.MODEL_REGISTRY
            and C.MODEL_REGISTRY[k]["mc_dropout"]
            and os.path.exists(os.path.join(C.MODELS_DIR, C.MODEL_REGISTRY[k]["file"]))]
    print("[info] models with live Dropout: %s" % ", ".join(keys))
    print("[info] the ensemble is excluded: MC Dropout is a per-network property, and "
          "averaging two networks' means would conflate epistemic uncertainty with "
          "inter-model disagreement")

    for key in keys:
        spec = C.MODEL_REGISTRY[key]
        C.banner("%s -- %d passes over inner_val (%d) and test (%d)"
                 % (key, T_PASSES, len(y_val), len(y_test)))
        # The 50-pass inference is by far the most expensive thing in this pipeline and
        # the calibration downstream of it is nearly free, so the passes are cached. The
        # cache is invalidated by a newer weights file, exactly as in step2.
        cache = os.path.join(C.PROBS_DIR, "%s_mc.npz" % key)
        model_file = os.path.join(C.MODELS_DIR, spec["file"])
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(model_file):
            z = np.load(cache)
            mean_val, var_val = z["mean_val"], z["var_val"]
            mean_test, var_test = z["mean_test"], z["var_test"]
            info = {"trunk_cached": bool(z["trunk_cached"]) if "trunk_cached" in z else None,
                    "dropout_layers_sampled": int(z["n_dropout"]) if "n_dropout" in z else None,
                    "batchnorm_layers_pinned": int(z["n_bn"]) if "n_bn" in z else None}
            elapsed = float(z["elapsed"]) if "elapsed" in z else 0.0
            print("[cache] reusing %d MC passes from %s"
                  % (T_PASSES, os.path.relpath(cache, HERE)), flush=True)
        else:
            model = C.load_model(key)
            t0 = time.time()
            passes_val, info = mc_dropout_predict(model, df_val, spec["img_size"], spec["prep"])
            passes_test, _ = mc_dropout_predict(model, df_test, spec["img_size"], spec["prep"])
            elapsed = time.time() - t0

            mean_val, var_val = passes_val.mean(axis=0), passes_val.var(axis=0)
            mean_test, var_test = passes_test.mean(axis=0), passes_test.var(axis=0)

            np.savez_compressed(
                cache, mean_val=mean_val, var_val=var_val,
                mean_test=mean_test, var_test=var_test,
                passes_test_head=passes_test[:, :200],
                trunk_cached=info["trunk_cached"], elapsed=elapsed,
                n_dropout=info["dropout_layers_sampled"],
                n_bn=info["batchnorm_layers_pinned"])
            del model
            tf.keras.backend.clear_session()

        cal = calibrate_thresholds(y_val, mean_val, var_val)
        zones = zone_table(y_test, mean_test, var_test, cal["tau_low"], cal["tau_high"])

        # Does sigma^2 actually track error? Two views: a point-biserial correlation, and
        # the AUC of using sigma^2 alone as an error detector, which is the more
        # interpretable of the two (0.5 = uncertainty says nothing about correctness).
        from sklearn.metrics import roc_auc_score
        err = ((mean_test >= 0.5).astype(int) != y_test).astype(int)
        err_auc = float(roc_auc_score(err, var_test)) if err.sum() else None
        corr = float(np.corrcoef(var_test, err)[0, 1])

        ece_mc, bins_mc = C.expected_calibration_error(y_test, mean_test)
        single = C.metrics_at(y_test, mean_test, 0.5)

        entry = {
            "label": spec["label"],
            "img_size": spec["img_size"],
            "implementation": dict(info, note=(
                "trunk_cached means the network's Dropout layers all sit after global "
                "pooling, so the deterministic backbone was evaluated once per image and "
                "only the stochastic head was replayed T times -- an exact restructuring, "
                "verified numerically against the full network before use")),
            "elapsed_seconds": elapsed,
            "seconds_per_image_50_passes": float(
                elapsed / (len(y_val) + len(y_test))),
            "thresholds": cal,
            "test_zones": zones,
            "mc_averaged_test_metrics": single,
            "uncertainty_vs_error": {
                "pearson_r_variance_vs_error": corr,
                "error_detection_auc": err_auc,
                "note": ("error_detection_auc is the AUC of ranking test images by "
                         "sigma^2 alone to find the misclassified ones; 0.5 would mean "
                         "the uncertainty signal carries no information about error"),
            },
            "calibration_after_mc": {
                "ece_10bin": ece_mc, "brier": C.brier_score(y_test, mean_test),
                "bins": bins_mc,
                "note": ("computed on MC-averaged probabilities, so NOT comparable to the "
                         "single-pass ECE in evaluation.json"),
            },
            "risk_coverage_test": risk_coverage(y_test, mean_test, var_test),
            "variance_summary": {
                "test_mean": float(var_test.mean()),
                "test_median": float(np.median(var_test)),
                "test_p95": float(np.quantile(var_test, 0.95)),
                "test_max": float(var_test.max()),
            },
        }
        report["models"][key] = entry

        g, yz, r = zones["GREEN"], zones["YELLOW"], zones["RED"]
        f = zones["_flagged_total"]
        print("\n  tau_low  = %.8f   tau_high = %.8f   (inner_val %.0f%% / %.0f%% quantiles)"
              % (cal["tau_low"], cal["tau_high"],
                 100 * (1 - REVIEW_BUDGET), 100 * (1 - RED_SHARE)))
        print("  GREEN  %5d (%5.2f%%)  acc %.4f  mean s2 %.6f" %
              (g["count"], 100 * g["fraction"], g["accuracy"] or 0, g["mean_variance"] or 0))
        print("  YELLOW %5d (%5.2f%%)  acc %s  mean s2 %s" %
              (yz["count"], 100 * yz["fraction"],
               "%.4f" % yz["accuracy"] if yz["accuracy"] is not None else "  n/a",
               "%.6f" % yz["mean_variance"] if yz["mean_variance"] is not None else "n/a"))
        print("  RED    %5d (%5.2f%%)  acc %s  mean s2 %s" %
              (r["count"], 100 * r["fraction"],
               "%.4f" % r["accuracy"] if r["accuracy"] is not None else "  n/a",
               "%.6f" % r["mean_variance"] if r["mean_variance"] is not None else "n/a"))
        print("  flagged %4.2f%% of cases captures %4.1f%% of all %d errors -> %.1fx enrichment"
              % (100 * f["fraction"], 100 * f["share_of_all_errors"],
                 zones["_total_errors"], f["error_enrichment"]))
        print("  MC-averaged accuracy %.4f | error-detection AUC %.4f | ECE %.4f"
              % (single["accuracy"], err_auc or 0, ece_mc))

    C.save_json(report, "mc_dropout.json")
    print("\n[done] step 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
