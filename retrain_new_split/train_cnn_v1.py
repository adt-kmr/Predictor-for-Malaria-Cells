"""
Retrain Custom CNN v1 on the 72/8/20 three-way split.

Why this run exists
-------------------
Every pre-augmentation model in this repo -- CNN v1 included -- trained on 80% of the
data and then used the *same* held-out 20% for early stopping, checkpoint selection AND
final reporting. RESULTS.md marks those rows "clean eval? no" for exactly that reason.
The reported 94.83% is therefore optimistically biased by an unknown amount, while the
augmented CNN v2 / DenseNet121 rows it is compared against are not.

This run removes that confound. The architecture, preprocessing, optimiser, callbacks
and learning-rate search are the original CNN v1 recipe, unchanged. The only thing that
changes is where the validation signal comes from:

    before : train on 22,048 (80%)  ->  early stop + checkpoint + report on 5,510 (20%)
    now    : train on 19,844 (72%)  ->  early stop + checkpoint on inner_val 2,204 (8%)
                                    ->  report on test 5,510 (20%), untouched

The 5,510 test images are byte-for-byte the ones CNN v1 was always scored on, so the old
and new numbers are directly comparable -- the difference between them is a measurement
of the selection bias, not of a different evaluation set.

Outcome (see README.md): the bias turned out to be undetectable for this architecture.
The clean run scores 94.94% against the biased 94.83%/94.85%, McNemar p=0.58/0.66. At
160K heavily-regularised parameters CNN v1 plateaus rather than overfits, so checkpoint
selection had almost nothing to exploit -- unlike DenseNet121, where the same protocol
change cost 1.9 points. The premise of the run was sound; the effect size was not.

Deliberately unchanged from the original recipe
-----------------------------------------------
  - build_custom_cnn imported from src/model.py, not copied, so the architecture cannot
    drift from the baseline this run is meant to reproduce.
  - rescale=1./255, no augmentation, 64x64, batch 32, class_mode binary.
  - LR grid over [1e-3, 1e-4, 1e-5] for 2 epochs each, then full training on the winner.
  - Adam, binary_crossentropy, EarlyStopping(patience=5, restore_best_weights=True),
    ModelCheckpoint(save_best_only=True), ReduceLROnPlateau(factor=0.5, patience=3).

Two documented deviations
-------------------------
  1. Epoch cap 8 -> 40. The original notebook's cap carried the comment "Limit steps so
     tests finish reasonably fast in this simulation. Replace with full for real run."
     This is the real run. 40 with patience 5 is the same budget train_custom_cnn_v2.py
     used, so v1 and v2 get equal opportunity to converge.
  2. The LR is selected from the search by lowest val_loss rather than hardcoded to
     1e-3. The original printed the search table and then hardcoded the answer anyway;
     with two balanced classes and only 2 probe epochs val_accuracy ties are common, and
     val_loss is the finer signal. If 1e-3 really is best, the search returns it.
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from splits_loader import load_splits, as_dataframe, CLASS_NAMES
from src.model import build_custom_cnn

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

IMG_SIZE = 64
BATCH = 32
SEARCH_EPOCHS = 2
FULL_EPOCHS = 40
PATIENCE = 5
SEED = 42

# Two formats on purpose. Keras 3 refuses a .h5 path in ModelCheckpoint (it accepts only
# the native .keras format there, even though model.save() still writes legacy HDF5 with
# a warning), so the live checkpoint has to be .keras. The .h5 is written once at the end
# because every other model in this repo is stored that way and the existing tooling
# expects it.
CKPT_PATH = os.path.join(MODELS_DIR, "cnn_v1_new_split.keras")
MODEL_PATH = os.path.join(MODELS_DIR, "cnn_v1_new_split.h5")
HISTORY_JSON = os.path.join(REPORTS_DIR, "cnn_v1_new_split_history.json")
HISTORY_CSV = os.path.join(REPORTS_DIR, "cnn_v1_new_split_history.csv")

# Opt-in only: reuse a completed learning-rate search from a previous run of this exact
# configuration instead of re-probing for ~13 minutes. Off by default so a plain
# `python train_cnn_v1.py` is always a full, self-contained run. When used, the output
# JSON records lr_search_reused=true so the provenance is never ambiguous.
REUSE_LR_SEARCH = "--reuse-lr-search" in sys.argv

np.random.seed(SEED)
tf.random.set_seed(SEED)

print(f"[info] TF {tf.__version__} | cores {NUM_CORES} | "
      f"GPUs {tf.config.list_physical_devices('GPU')}", flush=True)
print(f"[info] input {IMG_SIZE}x{IMG_SIZE} | batch {BATCH} | seed {SEED}", flush=True)

# ---- Data: the same three-way split the augmented CNN v2 / DenseNet runs used ----
splits = load_splits(verify_files=True)
df_train = as_dataframe(splits["train"])
df_val = as_dataframe(splits["inner_val"])

datagen = ImageDataGenerator(rescale=1.0 / 255)   # no augmentation: original v1 recipe


def flow(df, shuffle):
    # classes=CLASS_NAMES pins Parasitized->0, Uninfected->1, matching the
    # flow_from_directory ordering every existing model in this repo trained under.
    return datagen.flow_from_dataframe(
        df, directory=None, x_col="filename", y_col="class",
        classes=CLASS_NAMES, class_mode="binary",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
        shuffle=shuffle, seed=SEED, validate_filenames=False,
    )


train_gen = flow(df_train, True)
val_gen = flow(df_val, False)
print(f"[info] class_indices: {train_gen.class_indices}", flush=True)
print(f"[info] train {train_gen.samples} | inner_val {val_gen.samples} | "
      f"steps/epoch {len(train_gen)}", flush=True)
assert train_gen.class_indices == {"Parasitized": 0, "Uninfected": 1}

METRICS = [
    "accuracy",
    tf.keras.metrics.Precision(name="precision"),
    tf.keras.metrics.Recall(name="recall"),
    tf.keras.metrics.AUC(name="auc"),
]

run = {
    "model": "Custom_Malaria_CNN_v1_new_split",
    "architecture_source": "src/model.py::build_custom_cnn",
    "split": "72/8/20 three-way (new things/reports/splits.json)",
    "img_size": IMG_SIZE,
    "batch_size": BATCH,
    "seed": SEED,
    "search_epochs": SEARCH_EPOCHS,
    "augmentation": "none (matches original v1 recipe)",
    "train_samples": int(train_gen.samples),
    "inner_val_samples": int(val_gen.samples),
    "test_samples": len(splits["test"]["labels"]),
    "class_indices": train_gen.class_indices,
}
t_start = time.time()

LR_GRID = (1e-3, 1e-4, 1e-5)


def cached_lr_search():
    """A previous run's search, or None. Every field the result depends on must match."""
    if not (REUSE_LR_SEARCH and os.path.exists(HISTORY_JSON)):
        return None
    try:
        with open(HISTORY_JSON) as f:
            prev = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if "lr_search" not in prev or "best_lr" not in prev:
        return None
    # search_epochs was not recorded before this field existed; a cache without it is
    # rejected rather than assumed compatible.
    for k in ("img_size", "batch_size", "seed", "search_epochs", "augmentation",
              "architecture_source", "train_samples", "inner_val_samples"):
        if prev.get(k) != run.get(k):
            print(f"[info] ignoring cached LR search: {k} differs "
                  f"({prev.get(k)!r} != {run.get(k)!r})", flush=True)
            return None
    if [r["lr"] for r in prev["lr_search"]] != list(LR_GRID):
        print("[info] ignoring cached LR search: probed a different LR grid", flush=True)
        return None
    return prev["lr_search"]


# ---- A. Learning-rate search ----
search_results = cached_lr_search()
if search_results is not None:
    print(f"\n=== Learning-rate search (reused from {HISTORY_JSON}) ===", flush=True)
    run["lr_search_reused"] = True
else:
    run["lr_search_reused"] = False
    print(f"\n=== Learning-rate search ({SEARCH_EPOCHS} epochs each) ===", flush=True)
    search_results = []
    for lr in LR_GRID:
        print(f"\n--- probing lr={lr} ---", flush=True)
        tmp = build_custom_cnn((IMG_SIZE, IMG_SIZE, 3))
        tmp.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                    loss="binary_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        h = tmp.fit(train_gen, validation_data=val_gen, epochs=SEARCH_EPOCHS, verbose=2)
        search_results.append({
            "lr": lr,
            "val_accuracy": float(h.history["val_accuracy"][-1]),
            "val_loss": float(h.history["val_loss"][-1]),
            "elapsed_seconds": time.time() - t0,
        })
        del tmp
        tf.keras.backend.clear_session()

df = pd.DataFrame(search_results)
print("\nLearning-rate search results:")
print(df.to_string(index=False), flush=True)

best_lr = float(df.loc[df["val_loss"].idxmin(), "lr"])
print(f"\n[info] selected lr={best_lr}", flush=True)
run["lr_search"] = search_results
run["best_lr"] = best_lr

with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

# ---- B. Full training with the selected learning rate ----
# Rebuilt from scratch so the probe runs leave no trace in the final weights.
model = build_custom_cnn((IMG_SIZE, IMG_SIZE, 3))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_lr),
              loss="binary_crossentropy", metrics=METRICS)
model.summary()
run["total_params"] = int(model.count_params())

callbacks = [
    EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True, verbose=1),
    ModelCheckpoint(CKPT_PATH, monitor="val_loss", save_best_only=True, verbose=0),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    CSVLogger(HISTORY_CSV),
]

print(f"\n=== Full training (up to {FULL_EPOCHS} epochs, EarlyStopping patience "
      f"{PATIENCE} on inner_val) ===", flush=True)
t0 = time.time()
history = model.fit(train_gen, validation_data=val_gen, epochs=FULL_EPOCHS,
                    callbacks=callbacks, verbose=2)
elapsed = time.time() - t0

run["history"] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
run["epochs_ran"] = len(history.history["loss"])
run["train_elapsed_seconds"] = elapsed
run["total_elapsed_seconds"] = time.time() - t_start

best_epoch = int(np.argmin(history.history["val_loss"]))
run["best_epoch"] = best_epoch + 1
run["best_inner_val_loss"] = float(history.history["val_loss"][best_epoch])
run["best_inner_val_accuracy"] = float(history.history["val_accuracy"][best_epoch])
run["early_stopped"] = run["epochs_ran"] < FULL_EPOCHS

# EarlyStopping restored the best weights, so both of these match the checkpoint on disk.
model.save(CKPT_PATH)
model.save(MODEL_PATH)     # legacy HDF5, for parity with the rest of Models/
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

stop_note = " (early stopped)" if run["early_stopped"] else " (hit the epoch cap)"
print(f"\n[done] epochs ran          : {run['epochs_ran']}{stop_note}", flush=True)
print(f"[done] best epoch          : {run['best_epoch']}", flush=True)
print(f"[done] best inner_val loss : {run['best_inner_val_loss']:.4f}", flush=True)
print(f"[done] best inner_val acc  : {run['best_inner_val_accuracy']:.4f}", flush=True)
print(f"[done] training time       : {elapsed/60:.1f} min", flush=True)
print(f"[done] model   -> {CKPT_PATH}", flush=True)
print(f"[done] model   -> {MODEL_PATH}", flush=True)
print(f"[done] history -> {HISTORY_JSON}", flush=True)
print("\n[next] python evaluate_cnn_v1.py   # scores the held-out test set", flush=True)
