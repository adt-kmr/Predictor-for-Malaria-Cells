"""
Step 5 -- TinyML: convert every model to TFLite at three precisions and measure what the
compression actually costs.

The deployment target the paper argues for is a field clinic running on edge hardware
(Raspberry Pi class), where the binding constraints are flash footprint and single-image
latency, not throughput. So three variants are built per model and each is scored on the
full held-out test set rather than a sample -- an accuracy drop of "under half a point" is
a claim about the fifth-of-a-percent scale, and a 500-image subset cannot resolve it.

  float32   The converter's own baseline. Not the same file as the Keras model: TFLite
            strips the training graph and fuses ops, so this row separates "what
            conversion cost" from "what quantization cost". Skipping it would attribute
            both to quantization.

  float16   Weights stored at half precision, arithmetic still float. Roughly 2x smaller,
            and essentially lossless because the weight distribution of a trained CNN fits
            comfortably in float16's range.

  int8      Full integer quantization -- weights AND activations -- calibrated on a
            representative sample of TRAINING images. Roughly 4x smaller than float32 and
            the only variant that runs on integer-only accelerators. This is where an
            accuracy drop, if there is one, shows up.

Two details that decide whether the int8 numbers mean anything:

  * The representative dataset must come from the training split. Calibration observes the
    activation ranges of real inputs to choose per-tensor scales; drawing those images
    from the test set would leak it into the deployed artifact, which is precisely the
    kind of quiet contamination the three-way split exists to prevent.

  * The representative images must go through each model's own preprocessing. Feeding
    raw 0-255 pixels to a model calibrated for caffe-style mean-subtracted input produces
    activation ranges that are wrong by two orders of magnitude, and the resulting int8
    model is not slightly worse -- it is at chance.

Latency is measured single-image, batch 1, after warm-up, because that is the shape of the
deployment: one slide field at a time, not a batch of 64. The MC Dropout column multiplies
it by T=50, which is the honest cost of the uncertainty estimate on that hardware.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np

REPRESENTATIVE_N = 200      # calibration images drawn from the training split
LATENCY_RUNS = 60
LATENCY_WARMUP = 10
EVAL_BATCH = 64


def to_tflite(model, key, variant, rep_data):
    """Convert one Keras model to one TFLite variant, returning the bytes.

    TF 2.17 ships Keras 3, whose models `from_keras_model` cannot always trace directly.
    Exporting to a SavedModel first and converting that is the path that works for both
    the functional custom CNNs and the ImageNet backbones, so it is tried as the fallback
    rather than letting the whole step fail on one model.
    """
    import tensorflow as tf

    def build(converter):
        if variant == "float32":
            pass
        elif variant == "float16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif variant == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = rep_data
            # Force a fully integer kernel set. Without this the converter silently keeps
            # unsupported ops in float, producing a hybrid model that would be reported as
            # "int8" while not actually running on an integer-only accelerator.
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.float32
            converter.inference_output_type = tf.float32
        else:
            raise ValueError(variant)
        return converter.convert()

    try:
        return build(tf.lite.TFLiteConverter.from_keras_model(model)), "from_keras_model"
    except Exception as exc:                                    # noqa: BLE001
        print("        from_keras_model failed (%s) -- exporting a SavedModel first"
              % type(exc).__name__, flush=True)
        export_dir = os.path.join("/tmp", "export_%s" % key)
        model.export(export_dir)
        return build(tf.lite.TFLiteConverter.from_saved_model(export_dir)), "from_saved_model"


def tflite_predict(blob, x, batch=EVAL_BATCH):
    """Run a TFLite blob over an array of inputs, batched.

    The interpreter is allocated with batch size 1 by default; resizing the input tensor
    once and re-allocating amortises the per-call overhead, which otherwise dominates and
    would make the int8 model look slower than it is.
    """
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=blob, num_threads=os.cpu_count() or 8)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    preds = np.empty(len(x), dtype=np.float32)
    cursor = 0
    while cursor < len(x):
        chunk = x[cursor:cursor + batch]
        interp.resize_tensor_input(inp["index"], list(chunk.shape), strict=False)
        interp.allocate_tensors()
        interp.set_tensor(inp["index"], chunk.astype(inp["dtype"]))
        interp.invoke()
        preds[cursor:cursor + len(chunk)] = interp.get_tensor(out["index"]).reshape(-1)
        cursor += len(chunk)
    return preds


def measure_latency(blob, sample):
    """Median and mean single-image latency in ms, batch 1, after warm-up."""
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=blob, num_threads=os.cpu_count() or 8)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    one = sample[None, ...].astype(inp["dtype"])

    for _ in range(LATENCY_WARMUP):
        interp.set_tensor(inp["index"], one)
        interp.invoke()

    times = []
    for _ in range(LATENCY_RUNS):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], one)
        interp.invoke()
        interp.get_tensor(out["index"])
        times.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": float(np.median(times)),
            "mean_ms": float(np.mean(times)),
            "p90_ms": float(np.percentile(times, 90))}


def main():
    C.configure_threads()
    import tensorflow as tf

    C.banner("Step 5 -- TinyML: TFLite float32 / float16 / int8")
    splits = C.load_splits()
    y_test = np.array(splits["test"]["labels"])
    df_test = C.as_dataframe(splits["test"])

    keys = [k for k in C.PLOT_ORDER
            if k in C.MODEL_REGISTRY
            and os.path.exists(os.path.join(C.MODELS_DIR, C.MODEL_REGISTRY[k]["file"]))]

    tflite_dir = os.path.join(C.MODELS_DIR, "tflite")
    os.makedirs(tflite_dir, exist_ok=True)
    report = {
        "variants": ["float32", "float16", "int8"],
        "representative_images": REPRESENTATIVE_N,
        "representative_source": "training split only (never inner_val or test)",
        "latency": "batch 1, %d runs after %d warm-up, CPU with %d threads"
                   % (LATENCY_RUNS, LATENCY_WARMUP, os.cpu_count() or 8),
        "eval": "full held-out test set (%d images) for every variant" % len(y_test),
        "models": {},
    }

    rng = np.random.default_rng(C.SEED)

    for key in keys:
        spec = C.MODEL_REGISTRY[key]
        size, prep = spec["img_size"], spec["prep"]
        C.banner("%s (%dpx, %s)" % (key, size, prep))
        model = C.load_model(key)

        keras_path = os.path.join(C.MODELS_DIR, spec["file"])
        keras_mb = os.path.getsize(keras_path) / 1e6

        # Materialise the test set once, preprocessed, and reuse it for all three variants.
        print("      loading %d test images at %dpx" % (len(y_test), size), flush=True)
        gen = C.flow(df_test, size, prep, batch=256)
        xs = np.concatenate([gen[i][0] for i in range(len(gen))], axis=0)
        assert len(xs) == len(y_test), "loaded %d of %d" % (len(xs), len(y_test))

        rep_idx = rng.choice(len(splits["train"]["files"]), REPRESENTATIVE_N, replace=False)
        _, rep_x = C.load_images([splits["train"]["files"][i] for i in rep_idx], size, prep)

        def representative():
            for i in range(len(rep_x)):
                yield [rep_x[i:i + 1].astype(np.float32)]

        # Float reference from the Keras model itself, so "accuracy drop" is measured
        # against this model rather than against a number quoted from another script.
        keras_probs = model.predict(xs, batch_size=EVAL_BATCH, verbose=0).reshape(-1)
        keras_metrics = C.metrics_at(y_test, keras_probs, 0.5)
        print("      keras float32 reference: acc %.4f  auc %.4f"
              % (keras_metrics["accuracy"], keras_metrics["roc_auc"]), flush=True)

        entry = {
            "label": spec["label"],
            "img_size": size,
            "params": int(model.count_params()),
            "keras_file": spec["file"],
            "keras_size_mb": round(keras_mb, 3),
            "keras_reference": {"accuracy": keras_metrics["accuracy"],
                                "roc_auc": keras_metrics["roc_auc"],
                                "missed_infections": keras_metrics["missed_infections"],
                                "false_alarms": keras_metrics["false_alarms"]},
            "variants": {},
        }

        for variant in report["variants"]:
            t0 = time.time()
            try:
                blob, how = to_tflite(model, key, variant, representative)
            except Exception as exc:                             # noqa: BLE001
                print("      [FAIL] %s: %s: %s" % (variant, type(exc).__name__, str(exc)[:200]))
                entry["variants"][variant] = {"error": "%s: %s" % (type(exc).__name__,
                                                                   str(exc)[:300])}
                continue

            path = os.path.join(tflite_dir, "%s_%s.tflite" % (key, variant))
            with open(path, "wb") as f:
                f.write(blob)
            mb = len(blob) / 1e6

            probs = tflite_predict(blob, xs)
            m = C.metrics_at(y_test, probs, 0.5)
            lat = measure_latency(blob, xs[0])
            # Agreement with the float model at the prediction level. A model can match on
            # aggregate accuracy while disagreeing on many individual images, and for a
            # deployed artifact the second number is the one that matters.
            agree = float(np.mean((probs >= 0.5) == (keras_probs >= 0.5)))

            entry["variants"][variant] = {
                "file": "models/tflite/%s_%s.tflite" % (key, variant),
                "converted_via": how,
                "size_mb": round(mb, 4),
                "compression_vs_keras": round(keras_mb / mb, 2),
                "compression_vs_tflite_float32": None,       # filled in below
                "accuracy": m["accuracy"],
                "roc_auc": m["roc_auc"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "missed_infections": m["missed_infections"],
                "false_alarms": m["false_alarms"],
                "accuracy_drop_points_vs_keras": round(
                    100 * (keras_metrics["accuracy"] - m["accuracy"]), 4),
                "prediction_agreement_with_keras": agree,
                "latency": lat,
                "mc_dropout_50_pass_ms": round(lat["median_ms"] * 50, 1),
                "convert_seconds": round(time.time() - t0, 1),
            }
            print("      %-8s %7.3f MB  acc %.4f (%+.3f pts)  agree %.4f  "
                  "%.2f ms/img  50-pass %.0f ms"
                  % (variant, mb, m["accuracy"],
                     -entry["variants"][variant]["accuracy_drop_points_vs_keras"],
                     agree, lat["median_ms"],
                     entry["variants"][variant]["mc_dropout_50_pass_ms"]), flush=True)

        base = entry["variants"].get("float32", {}).get("size_mb")
        if base:
            for variant, v in entry["variants"].items():
                if "size_mb" in v:
                    v["compression_vs_tflite_float32"] = round(base / v["size_mb"], 2)

        report["models"][key] = entry
        del model, xs
        tf.keras.backend.clear_session()

    C.save_json(report, "tinyml.json")
    print("\n[done] step 5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
