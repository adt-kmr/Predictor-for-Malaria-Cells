"""
Train Custom CNN v2 (plan.md Tier 1 #1) from scratch at 64x64.

Training protocol is deliberately identical to the original custom CNN run
(Scripts/build_notebook_02.py -> Notebooks/02_Model_Training.ipynb):
  - ImageDataGenerator(rescale=1./255, validation_split=0.2), no augmentation
  - flow_from_directory on cell_images/, 64x64, batch 32, class_mode='binary'
  - learning-rate grid search over [1e-3, 1e-4, 1e-5], 2 epochs each
  - full training with the best LR, Adam, binary_crossentropy
  - EarlyStopping(patience=5, restore_best_weights=True)
  - ModelCheckpoint(save_best_only=True)
  - ReduceLROnPlateau(factor=0.5, patience=3)

The one intentional deviation: the original notebook capped full training at 8 epochs
with the comment "Limit steps so tests finish reasonably fast in this simulation.
Replace with full for real run." This is the real run, so the cap is raised to 40 and
EarlyStopping decides when to stop.

Keeping the split, preprocessing and eval harness identical is what makes the resulting
accuracy directly comparable to the v1 CNN's ~95% and the ResNet50 variants' 65-81%
(plan.md rule 3).
"""
import os
import sys
import json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import build_custom_cnn_v2, LAST_CONV_LAYER

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

IMG_SIZE = 64
BATCH = 32
SEARCH_EPOCHS = 2
FULL_EPOCHS = 40
SEED = 42

MODEL_PATH = os.path.join(MODELS_DIR, "custom_cnn_v2_model.h5")
HISTORY_JSON = os.path.join(REPORTS_DIR, "custom_cnn_v2_history.json")
HISTORY_CSV = os.path.join(REPORTS_DIR, "custom_cnn_v2_history.csv")

np.random.seed(SEED)
tf.random.set_seed(SEED)

print(f"[info] TF {tf.__version__} | cores {NUM_CORES} | GPUs {tf.config.list_physical_devices('GPU')}",
      flush=True)
print(f"[info] input {IMG_SIZE}x{IMG_SIZE} | batch {BATCH} | data {DATA_DIR}", flush=True)

# ---- Data (same generator config as the v1 CNN run) ----
datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
train_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
    class_mode="binary", subset="training", seed=SEED,
)
val_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
    class_mode="binary", subset="validation", seed=SEED,
)
print(f"[info] class_indices: {train_gen.class_indices}", flush=True)
print(f"[info] train {train_gen.samples} | val {val_gen.samples} | steps/epoch {len(train_gen)}",
      flush=True)

METRICS = [
    "accuracy",
    tf.keras.metrics.Precision(name="precision"),
    tf.keras.metrics.Recall(name="recall"),
    tf.keras.metrics.AUC(name="auc"),
]

run = {
    "model": "Custom_Malaria_CNN_v2",
    "img_size": IMG_SIZE,
    "batch_size": BATCH,
    "seed": SEED,
    "train_samples": int(train_gen.samples),
    "val_samples": int(val_gen.samples),
    "class_indices": train_gen.class_indices,
    "grad_cam_layer": LAST_CONV_LAYER,
    "augmentation": "none (matches v1 CNN harness)",
}
t_start = time.time()

# ---- A. Hyperparameter search over learning rate ----
print("\n=== Learning-rate search ===", flush=True)
search_results = []
for lr in (1e-3, 1e-4, 1e-5):
    print(f"\n--- probing lr={lr} for {SEARCH_EPOCHS} epochs ---", flush=True)
    tmp = build_custom_cnn_v2((IMG_SIZE, IMG_SIZE, 3))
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

# Pick on val_loss: with two classes at 50/50 and only 2 epochs, val_accuracy ties are
# common, and loss is the finer-grained signal for which LR is actually converging.
best_lr = float(df.loc[df["val_loss"].idxmin(), "lr"])
print(f"\n[info] selected lr={best_lr}", flush=True)
run["lr_search"] = search_results
run["best_lr"] = best_lr

with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

# ---- B. Full training with the selected learning rate ----
model = build_custom_cnn_v2((IMG_SIZE, IMG_SIZE, 3))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_lr),
              loss="binary_crossentropy", metrics=METRICS)
model.summary()
run["total_params"] = int(model.count_params())

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    CSVLogger(HISTORY_CSV),
]

print(f"\n=== Full training (up to {FULL_EPOCHS} epochs, EarlyStopping patience 5) ===",
      flush=True)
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
run["best_val_loss"] = float(history.history["val_loss"][best_epoch])
run["best_val_accuracy"] = float(history.history["val_accuracy"][best_epoch])

# EarlyStopping restored the best weights, so this overwrite matches the checkpoint.
model.save(MODEL_PATH)
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

print(f"\n[done] epochs ran      : {run['epochs_ran']}", flush=True)
print(f"[done] best epoch      : {run['best_epoch']}", flush=True)
print(f"[done] best val_loss   : {run['best_val_loss']:.4f}", flush=True)
print(f"[done] best val_acc    : {run['best_val_accuracy']:.4f}", flush=True)
print(f"[done] training time   : {elapsed/60:.1f} min", flush=True)
print(f"[done] model  -> {MODEL_PATH}", flush=True)
print(f"[done] history-> {HISTORY_JSON}", flush=True)
