"""
Train Custom CNN v2 or DenseNet121 WITH augmentation on the three-way split.

Usage:  python train_aug.py cnn_v2
        python train_aug.py densenet

Why augmentation: both un-augmented runs overfit clearly -- DenseNet121 reached 99.4%
train vs 95.3% val, CNN v2 97.6% vs 95.0%. With 27.5k images and no augmentation the
models memorise. Malaria cell patches have no canonical orientation, so rotations and
both flips are label-preserving and free.

fill_mode='constant', cval=0 matters here: the segmented cells sit on a pure black
(0,0,0) background (verified), so rotation must fill new corners with black. The default
'nearest' would smear cell-edge pixels outward and create rotation artifacts correlated
with the transform -- something a network can learn instead of the actual pathology.

Augmentation is applied to the training set only. inner_val and test are clean.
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
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splits import build_splits, as_dataframe, CLASS_NAMES
from model_v2 import build_custom_cnn_v2

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

WHICH = (sys.argv[1] if len(sys.argv) > 1 else "cnn_v2").lower()
assert WHICH in ("cnn_v2", "densenet"), f"unknown model {WHICH}"

BATCH = 32
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

if WHICH == "cnn_v2":
    IMG_SIZE, PREP = 64, "rescale"
    MODEL_PATH = os.path.join(MODELS_DIR, "best_cnn_v2_aug.h5")
    TAG = "cnn_v2_aug"
else:
    IMG_SIZE, PREP = 96, "densenet"
    MODEL_PATH = os.path.join(MODELS_DIR, "best_densenet_aug.h5")
    TAG = "densenet_aug"

HISTORY_JSON = os.path.join(REPORTS_DIR, f"{TAG}_history.json")

print(f"[info] TF {tf.__version__} | cores {NUM_CORES} | GPUs {tf.config.list_physical_devices('GPU')}", flush=True)
print(f"[info] model={WHICH} | input {IMG_SIZE}px | prep={PREP} | batch {BATCH}", flush=True)

# ---- Data ----
splits = build_splits()
df_train = as_dataframe(splits["train"])
df_val = as_dataframe(splits["inner_val"])

AUG = dict(
    rotation_range=40,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="constant",
    cval=0,
)
base_kw = ({"preprocessing_function": densenet_preprocess} if PREP == "densenet"
           else {"rescale": 1.0 / 255})

train_datagen = ImageDataGenerator(**base_kw, **AUG)
eval_datagen = ImageDataGenerator(**base_kw)


def flow(datagen, df, shuffle):
    return datagen.flow_from_dataframe(
        df, directory=None, x_col="filename", y_col="class",
        classes=CLASS_NAMES, class_mode="binary",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
        shuffle=shuffle, seed=SEED, validate_filenames=False,
    )


train_gen = flow(train_datagen, df_train, True)
val_gen = flow(eval_datagen, df_val, False)
print(f"[info] train {train_gen.samples} (augmented) | inner_val {val_gen.samples} | "
      f"steps/epoch {len(train_gen)}", flush=True)
print(f"[info] augmentation: {AUG}", flush=True)

METRICS = ["accuracy",
           tf.keras.metrics.Precision(name="precision"),
           tf.keras.metrics.Recall(name="recall"),
           tf.keras.metrics.AUC(name="auc")]

run = {"model": TAG, "img_size": IMG_SIZE, "preprocessing": PREP, "batch_size": BATCH,
       "seed": SEED, "augmentation": {k: str(v) for k, v in AUG.items()},
       "train_samples": int(train_gen.samples), "inner_val_samples": int(val_gen.samples)}
t_start = time.time()


def cb(csv_name, patience):
    return [
        EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        CSVLogger(os.path.join(REPORTS_DIR, csv_name)),
    ]


if WHICH == "cnn_v2":
    # Augmentation makes each epoch noisier and convergence slower, so the epoch budget
    # and patience are both larger than the un-augmented run (40 epochs / patience 5).
    model = build_custom_cnn_v2((IMG_SIZE, IMG_SIZE, 3))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=METRICS)
    run["total_params"] = int(model.count_params())
    print(f"\n=== Training CNN v2 + augmentation (up to 45 epochs, patience 8) ===", flush=True)
    h = model.fit(train_gen, validation_data=val_gen, epochs=45,
                  callbacks=cb(f"{TAG}_history.csv", 8), verbose=2)
    run["history"] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    run["epochs_ran"] = len(h.history["loss"])
else:
    base = tf.keras.applications.DenseNet121(
        weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap_layer")(base.output)
    x = tf.keras.layers.Dropout(0.4, name="drop_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="dense_1")(x)
    x = tf.keras.layers.Dropout(0.4, name="drop_2")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="classifier")(x)
    model = tf.keras.models.Model(base.input, out, name="DenseNet121_Malaria_Aug")
    run["total_params"] = int(model.count_params())

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=METRICS)
    print("\n=== Stage 1: head only, backbone frozen (2 epochs @ lr 1e-3) ===", flush=True)
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=2,
                   callbacks=cb(f"{TAG}_stage1.csv", 99), verbose=2)
    run["stage1"] = {k: [float(v) for v in vals] for k, vals in h1.history.items()}

    base.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="binary_crossentropy", metrics=METRICS)
    n_tr = sum(1 for l in base.layers if l.trainable)
    print(f"\n=== Stage 2: FULL fine-tune ({n_tr}/{len(base.layers)} layers, "
          f"up to 14 epochs @ lr 1e-4, patience 4) ===", flush=True)
    h = model.fit(train_gen, validation_data=val_gen, epochs=14,
                  callbacks=cb(f"{TAG}_stage2.csv", 4), verbose=2)
    run["history"] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    run["epochs_ran"] = len(h.history["loss"])

best = int(np.argmin(run["history"]["val_loss"]))
run["best_epoch"] = best + 1
run["best_val_loss"] = float(run["history"]["val_loss"][best])
run["best_val_accuracy"] = float(run["history"]["val_accuracy"][best])
run["elapsed_seconds"] = time.time() - t_start

model.save(MODEL_PATH)
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

print(f"\n[done] best epoch    : {run['best_epoch']}", flush=True)
print(f"[done] best val_loss : {run['best_val_loss']:.4f}", flush=True)
print(f"[done] best val_acc  : {run['best_val_accuracy']:.4f}", flush=True)
print(f"[done] elapsed       : {run['elapsed_seconds']/60:.1f} min", flush=True)
print(f"[done] model  -> {MODEL_PATH}", flush=True)
print(f"[done] history-> {HISTORY_JSON}", flush=True)
