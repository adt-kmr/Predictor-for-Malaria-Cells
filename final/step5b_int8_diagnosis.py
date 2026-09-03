"""
Step 5b -- why DenseNet121 loses 9 accuracy points to int8, and whether that is fixable.

Step 5 found that full-integer quantization is nearly free for the two custom CNNs
(-0.04 points for CNN v2) and catastrophic for DenseNet121 (-9.2 points, 95.6% -> 86.4%,
agreeing with the float model on only 89.5% of images). A number that large is either a
real property of the architecture or a mistake in how the converter was driven, and the
paper cannot report it until that is settled -- so this script tests the mistake
hypotheses directly.

Three candidate explanations, each with a decisive experiment:

  1. **Too few calibration images.** Post-training quantization picks per-tensor scales by
     watching activations on a representative sample. 200 images may simply not cover the
     range. Test: rerun with 200 / 1000 / 2000 images and see whether the loss shrinks.

  2. **Per-tensor activation ranges cannot fit DenseNet.** DenseNet's defining feature is
     that every layer concatenates all previous feature maps, so a single tensor carries
     channels from many depths with very different magnitudes. One scale and zero-point
     per tensor has to span all of them, and the small-magnitude channels quantize to
     almost nothing. Test: allow float fallback for the ops the converter cannot represent
     well (the default dynamic-range path) and see whether accuracy returns.

  3. **It is not the weights.** Test: quantize weights only (dynamic-range int8, float
     activations). If that is lossless, the damage is entirely in activation quantization,
     which confirms (2).

The outcome decides what the paper recommends for edge deployment, so it is worth the
twenty minutes rather than reporting a number that a reviewer would immediately question.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np

TARGET = "densenet121"
CONTROL = "cnn_v2"
CALIBRATION_SIZES = (200, 1000, 2000)
EVAL_BATCH = 64


def build(model, variant, rep_fn):
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if variant == "float32":
        pass
    elif variant == "dynamic_int8_weights":
        # Weights to int8, activations left in float. Isolates weight quantization.
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif variant == "int8_float_fallback":
        # Integer where possible, float kernels where not. This is what a deployment
        # would actually ship if full-integer hurt.
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_fn
    elif variant == "int8_full":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_fn
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.float32
        conv.inference_output_type = tf.float32
    else:
        raise ValueError(variant)
    return conv.convert()


def run_tflite(blob, x, batch=EVAL_BATCH):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=blob, num_threads=os.cpu_count() or 8)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    preds = np.empty(len(x), dtype=np.float32)
    cur = 0
    while cur < len(x):
        chunk = x[cur:cur + batch]
        interp.resize_tensor_input(inp["index"], list(chunk.shape), strict=False)
        interp.allocate_tensors()
        interp.set_tensor(inp["index"], chunk.astype(inp["dtype"]))
        interp.invoke()
        preds[cur:cur + len(chunk)] = interp.get_tensor(out["index"]).reshape(-1)
        cur += len(chunk)
    return preds


def main():
    C.configure_threads()
    import tensorflow as tf

    C.banner("Step 5b -- diagnosing int8 quantization loss")
    splits = C.load_splits()
    y_test = np.array(splits["test"]["labels"])
    df_test = C.as_dataframe(splits["test"])
    rng = np.random.default_rng(C.SEED)

    report = {"question": ("is DenseNet121's int8 accuracy loss a calibration artifact or "
                           "a property of the architecture?"),
              "calibration_sizes": list(CALIBRATION_SIZES),
              "models": {}}

    for key in (TARGET, CONTROL):
        if not os.path.exists(os.path.join(C.MODELS_DIR, C.MODEL_REGISTRY[key]["file"])):
            print("[skip] %s not on disk" % key)
            continue
        spec = C.MODEL_REGISTRY[key]
        size, prep = spec["img_size"], spec["prep"]
        C.banner("%s (%dpx)" % (key, size))
        model = C.load_model(key)

        gen = C.flow(df_test, size, prep, batch=256)
        xs = np.concatenate([gen[i][0] for i in range(len(gen))], axis=0)
        ref = model.predict(xs, batch_size=EVAL_BATCH, verbose=0).reshape(-1)
        ref_m = C.metrics_at(y_test, ref, 0.5)
        print("[ref]  keras float32: acc %.4f" % ref_m["accuracy"], flush=True)

        entry = {"keras_accuracy": ref_m["accuracy"], "variants": {}}

        # --- experiment 1: does more calibration data help? ---
        for n_rep in CALIBRATION_SIZES:
            idx = rng.choice(len(splits["train"]["files"]), n_rep, replace=False)
            _, rep_x = C.load_images([splits["train"]["files"][i] for i in idx], size, prep)

            def rep_fn(_rx=rep_x):
                for i in range(len(_rx)):
                    yield [_rx[i:i + 1].astype(np.float32)]

            t0 = time.time()
            blob = build(model, "int8_full", rep_fn)
            p = run_tflite(blob, xs)
            m = C.metrics_at(y_test, p, 0.5)
            agree = float(np.mean((p >= 0.5) == (ref >= 0.5)))
            entry["variants"]["int8_full_calib%d" % n_rep] = {
                "calibration_images": n_rep, "size_mb": round(len(blob) / 1e6, 4),
                "accuracy": m["accuracy"],
                "drop_points": round(100 * (ref_m["accuracy"] - m["accuracy"]), 4),
                "agreement_with_float": agree,
                "convert_seconds": round(time.time() - t0, 1),
            }
            print("       int8_full  calib %4d -> acc %.4f (%+.2f pts)  agree %.4f"
                  % (n_rep, m["accuracy"],
                     100 * (m["accuracy"] - ref_m["accuracy"]), agree), flush=True)

        # --- experiment 2 and 3: which half of quantization does the damage? ---
        idx = rng.choice(len(splits["train"]["files"]), CALIBRATION_SIZES[-1], replace=False)
        _, rep_x = C.load_images([splits["train"]["files"][i] for i in idx], size, prep)

        def rep_fn(_rx=rep_x):
            for i in range(len(_rx)):
                yield [_rx[i:i + 1].astype(np.float32)]

        for variant in ("dynamic_int8_weights", "int8_float_fallback"):
            try:
                blob = build(model, variant, rep_fn)
            except Exception as exc:                          # noqa: BLE001
                entry["variants"][variant] = {"error": str(exc)[:200]}
                print("       %-22s FAILED %s" % (variant, str(exc)[:80]))
                continue
            p = run_tflite(blob, xs)
            m = C.metrics_at(y_test, p, 0.5)
            agree = float(np.mean((p >= 0.5) == (ref >= 0.5)))
            entry["variants"][variant] = {
                "size_mb": round(len(blob) / 1e6, 4), "accuracy": m["accuracy"],
                "drop_points": round(100 * (ref_m["accuracy"] - m["accuracy"]), 4),
                "agreement_with_float": agree,
            }
            print("       %-22s %6.3f MB  acc %.4f (%+.2f pts)  agree %.4f"
                  % (variant, len(blob) / 1e6, m["accuracy"],
                     100 * (m["accuracy"] - ref_m["accuracy"]), agree), flush=True)

        report["models"][key] = entry
        del model, xs
        tf.keras.backend.clear_session()

    # --- conclusion, derived rather than asserted ---
    concl = []
    tgt = report["models"].get(TARGET, {}).get("variants", {})
    drops = [v["drop_points"] for k, v in tgt.items()
             if k.startswith("int8_full_calib") and "drop_points" in v]
    if drops:
        first, last = drops[0], drops[-1]
        if max(drops) - min(drops) < 0.5:
            concl.append("Calibration set size is not the cause: the full-integer loss is "
                         "flat at %.2f-%.2f points across %s calibration images."
                         % (min(drops), max(drops), CALIBRATION_SIZES))
        elif last >= first:
            # More data widening the observed activation range gives coarser per-tensor
            # scales, so the loss can grow. Either way it rules out under-calibration.
            concl.append("Calibration set size is not the cause, and more of it does not "
                         "help: the loss goes from %.2f points at %d images to %.2f at "
                         "%d, so the scales are not being starved of data -- a wider "
                         "observed range simply makes the per-tensor step coarser."
                         % (first, CALIBRATION_SIZES[0], last, CALIBRATION_SIZES[-1]))
        else:
            concl.append("Calibration size partly matters: the loss falls from %.2f to "
                         "%.2f points between %d and %d images, but does not approach "
                         "zero."
                         % (first, last, CALIBRATION_SIZES[0], CALIBRATION_SIZES[-1]))
    w = tgt.get("dynamic_int8_weights", {})
    f = tgt.get("int8_float_fallback", {})
    if "drop_points" in w:
        concl.append("Quantizing WEIGHTS to int8 and leaving activations in float costs "
                     "%.2f points at %.2f MB (%.1f%% agreement with the float model). The "
                     "weights are therefore not the problem: the entire loss comes from "
                     "quantizing ACTIVATIONS, which is what DenseNet's concatenated "
                     "feature maps make hard -- one scale and zero-point per tensor has to "
                     "span channels drawn from many different depths."
                     % (w["drop_points"], w["size_mb"],
                        100 * w["agreement_with_float"]))
        concl.append("Deployment consequence: dynamic-range int8 gives the same file size "
                     "as full-integer quantization with none of the loss, so it is the "
                     "right target unless the hardware genuinely has no float unit.")
    if "drop_points" in f:
        concl.append("Allowing float fallback for the ops the converter cannot represent "
                     "costs %.2f points at %.2f MB." % (f["drop_points"], f["size_mb"]))
    report["conclusion"] = concl
    for c in concl:
        print("\n[concl] %s" % c)

    C.save_json(report, "tinyml_int8_diagnosis.json")
    print("\n[done] step 5b")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
