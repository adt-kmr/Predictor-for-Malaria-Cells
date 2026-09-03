"""
Step 1 -- gather every model the paper compares into final/models/, and prove each one
loads and is the network it claims to be.

Three of the four are copied from where earlier experiments left them; ResNet50 is
produced by train_resnet50.py in this folder. Copying rather than referencing the
originals matters because `final/` is meant to be the self-contained artifact behind the
paper: the numbers, the figures and the weights that produced them should sit together
and stay together even if the exploratory folders are later cleaned up.

Provenance of each source file:

  cnn_v1        retrain_new_split/models/cnn_v1_new_split.keras
                The baseline architecture (3 conv blocks + GAP, 159 K params) retrained on
                THIS split. The repo's older `Models/best_model.h5` is the same
                architecture but was trained under the 80/20 convention where the reported
                split also drove early stopping, so its numbers are optimistically biased
                and cannot sit in a table next to the clean ones.

  cnn_v2        new things/models/best_cnn_v2_aug.h5
                Residual + squeeze-and-excitation CNN, trained from scratch with
                augmentation on this split. The un-augmented `custom_cnn_v2_model.h5`
                variant is not used: it overfit (97.6% train vs 95.0% val) and the
                augmented run is the one the paper reports.

  densenet121   new things/models/best_densenet_aug.h5
                ImageNet DenseNet121, all 427 backbone layers unfrozen, augmented.

  resnet50      final/models/resnet50_aug.h5
                Written directly by train_resnet50.py -- see that file for why the three
                pre-existing ResNet50 checkpoints could not be reused.

The verification pass is not ceremony. A silently mismatched file -- an un-augmented
checkpoint copied in place of the augmented one, or an .h5 that Keras 3 loads with a
reordered graph -- produces plausible-looking numbers that are wrong in a way no
downstream step would catch. So each model is loaded, its parameter count and input shape
recorded, and its Grad-CAM target layer resolved by name, which is the one thing step4
cannot recover from if it is wrong.
"""
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

SOURCES = {
    "cnn_v1": os.path.join(C.ROOT, "retrain_new_split", "models", "cnn_v1_new_split.keras"),
    "cnn_v2": os.path.join(C.ROOT, "new things", "models", "best_cnn_v2_aug.h5"),
    "densenet121": os.path.join(C.ROOT, "new things", "models", "best_densenet_aug.h5"),
    # resnet50 is written straight into final/models/ by train_resnet50.py.
    "resnet50": None,
}


def sha256(path, chunk=1 << 20):
    """Content hash, so a later run can tell whether a weights file changed underneath it."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    C.configure_threads()
    import tensorflow as tf

    C.banner("Step 1 -- collect and verify models")
    manifest, missing, deferred = {}, [], []

    for key, spec in C.MODEL_REGISTRY.items():
        dest = os.path.join(C.MODELS_DIR, spec["file"])
        src = SOURCES[key]

        if src is not None:
            if not os.path.exists(src):
                print("[MISS] %-12s source not found: %s" % (key, src))
                missing.append(key)
                continue
            # Re-copy only when the destination differs, so reruns are cheap and the
            # mtime stays meaningful.
            if not os.path.exists(dest) or os.path.getsize(dest) != os.path.getsize(src):
                shutil.copy2(src, dest)
                print("[copy] %-12s %s -> models/%s"
                      % (key, os.path.relpath(src, C.ROOT), spec["file"]))
            else:
                print("[keep] %-12s models/%s already present" % (key, spec["file"]))
        elif not os.path.exists(dest):
            # No copyable source and no file: this model comes from a training run in
            # this folder that has not been done. Optional models are reported and
            # skipped; a missing non-optional model is a broken setup and fails.
            print("[skip] %-12s models/%s not present -- %s"
                  % (key, spec["file"],
                     "not trained yet; every step will omit it"
                     if spec.get("optional") else "MISSING and required"))
            (deferred if spec.get("optional") else missing).append(key)
            continue
        else:
            print("[keep] %-12s models/%s (produced by train_resnet50.py)"
                  % (key, spec["file"]))

        model = tf.keras.models.load_model(dest, compile=False)

        # Resolve the Grad-CAM target now. Getting this wrong is silent later: step4 would
        # fall back to some other layer and produce heatmaps at the wrong receptive field.
        layer_name = spec["gradcam_layer"]
        try:
            target = model.get_layer(layer_name)
            target_shape = [None if d is None else int(d) for d in target.output.shape]
            layer_ok = True
        except ValueError:
            target_shape, layer_ok = None, False

        in_shape = [None if d is None else int(d) for d in model.inputs[0].shape]
        n_dropout = sum(1 for layer in model.layers
                        if isinstance(layer, tf.keras.layers.Dropout))

        entry = {
            "key": key,
            "label": spec["label"],
            "file": spec["file"],
            "source": os.path.relpath(src, C.ROOT) if src else "final/train_resnet50.py",
            "size_mb": round(os.path.getsize(dest) / 1e6, 3),
            "sha256": sha256(dest)[:16],
            "params_total": int(model.count_params()),
            "params_trainable": int(sum(
                int(w.shape.num_elements()) for w in model.trainable_weights)),
            "layers": len(model.layers),
            "dropout_layers": n_dropout,
            "input_shape": in_shape,
            "img_size": spec["img_size"],
            "preprocessing": spec["prep"],
            "gradcam_layer": layer_name,
            "gradcam_layer_found": layer_ok,
            "gradcam_layer_shape": target_shape,
            "mc_dropout_capable": bool(n_dropout > 0),
        }
        manifest[key] = entry

        print("       params {:>10,}  layers {:>3}  dropout {:>2}  input {}  gradcam {} {}"
              .format(entry["params_total"], entry["layers"], n_dropout,
                      in_shape, layer_name,
                      target_shape if layer_ok else "!! NOT FOUND !!"))

        # Both of these are load-bearing assumptions for later steps, so they fail loudly
        # here rather than producing quietly wrong figures three scripts downstream.
        assert layer_ok, "%s: Grad-CAM layer %r not in the loaded graph" % (key, layer_name)
        assert in_shape[1] == spec["img_size"], \
            "%s: registry says %dpx but the graph wants %s" % (key, spec["img_size"], in_shape)
        assert n_dropout > 0 or not spec["mc_dropout"], \
            "%s: registry claims MC Dropout support but the graph has no Dropout layers" % key

        del model
        tf.keras.backend.clear_session()

    manifest["_ensemble"] = {
        "label": C.ENSEMBLE["label"],
        "members": C.ENSEMBLE["members"],
        "note": ("not a file on disk -- a weighted average of member probabilities; the "
                 "weight and decision threshold are fitted on inner_val by step2"),
    }
    C.save_json(manifest, "model_manifest.json")

    print("\n[summary] %d/%d models present" % (len(C.MODEL_REGISTRY) - len(missing),
                                                len(C.MODEL_REGISTRY)))
    if missing:
        print("[summary] missing: %s" % ", ".join(missing))
        return 1
    print("[summary] all models load, all Grad-CAM targets resolve, all input sizes match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
