"""
Retrain ResNet50 on the clean 72/8/20 split, under the DenseNet121 recipe.

Why retrain at all. Three ResNet50 variants already exist in the repo, and none of them
can appear in the paper's final table:

  * `Models/resnet50_model.h5` -- 64px, 3 epochs, frozen backbone: 65.9% accuracy.
  * `Models/resnet50_model_retrained.h5` -- 64px, 30 epochs, frozen backbone: 70.8%.
  * `Models/resnet50_model_finetuned.h5` -- 160px, last residual block unfrozen: 81.3%.

All three were trained with `flow_from_directory(validation_split=0.2)`, so the images
they were scored on are not the held-out test set of this split -- the numbers are
optimistically biased AND scored on a different sample, which is the one combination that
cannot be repaired after the fact. Beyond that, all three fed the backbone `rescale=1/255`
inputs while the ImageNet weights expect `resnet50.preprocess_input` (caffe-style BGR
channel reversal and mean subtraction). Feeding the wrong input distribution to a
pretrained backbone throws away most of the benefit of pretraining, which is a large part
of why they capped so far below the custom CNNs.

So the row in the paper would have been comparing a well-tuned DenseNet121 against a
mis-preprocessed ResNet50, and attributing the gap to the architecture. This run removes
that confound by giving ResNet50 exactly what DenseNet121 got:

  * the same 72/8/20 split, with early stopping and checkpointing on inner_val only;
  * the same 96x96 input, the same augmentation, the same batch size and seed;
  * the same head (GAP -> Dropout -> Dense(256) -> Dropout -> sigmoid), which is also what
    keeps MC Dropout available on this model;
  * the same two-stage schedule -- frozen warm-up, then FULL fine-tune of every backbone
    layer at 1e-4, the choice that mattered more than the backbone itself for DenseNet;
  * and the architecture's own preprocess_input.

96x96 is a real constraint for ResNet50, not a neutral choice: its stem plus four
stride-2 stages downsample by 32x, so the map reaching GAP is 3x3. That is the same 3x3
DenseNet121 gets at this resolution, which is what makes the comparison fair, but it is
worth stating that neither backbone is running at its native 224x224.

Usage:  python train_resnet50.py            (~2-3 h, CPU)
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger)

NUM_CORES = C.configure_threads()

IMG_SIZE = 96
BATCH = 32
SEED = C.SEED
np.random.seed(SEED)
tf.random.set_seed(SEED)

# .keras, not .h5: Keras 3.4 ModelCheckpoint refuses any other extension. The legacy
# HDF5 models copied in by step1 still load fine, so the folder mixes both formats.
MODEL_PATH = os.path.join(C.MODELS_DIR, "resnet50_aug.keras")
HISTORY_JSON = os.path.join(C.REPORTS_DIR, "resnet50_aug_history.json")

C.banner("ResNet50 full fine-tune on the clean 72/8/20 split")
print("[info] TF %s | cores %d | GPUs %s"
      % (tf.__version__, NUM_CORES, tf.config.list_physical_devices("GPU")), flush=True)
print("[info] input %dpx | preprocessing resnet50.preprocess_input | batch %d"
      % (IMG_SIZE, BATCH), flush=True)

# ---- Data -----------------------------------------------------------------------------
# Identical to the DenseNet121 augmented run. fill_mode='constant', cval=0 matters: the
# segmented cells sit on a pure black background, so rotation must fill new corners with
# black. The default 'nearest' smears cell-edge pixels outward and creates artifacts
# correlated with the transform -- something a network learns instead of the pathology.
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

splits = C.load_splits()
df_train = C.as_dataframe(splits["train"])
df_val = C.as_dataframe(splits["inner_val"])

train_datagen = ImageDataGenerator(preprocessing_function=resnet_preprocess, **AUG)
eval_datagen = ImageDataGenerator(preprocessing_function=resnet_preprocess)


def flow(datagen, df, shuffle):
    return datagen.flow_from_dataframe(
        df, directory=None, x_col="filename", y_col="class",
        classes=C.CLASS_NAMES, class_mode="binary",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
        shuffle=shuffle, seed=SEED, validate_filenames=False)


train_gen = flow(train_datagen, df_train, True)
val_gen = flow(eval_datagen, df_val, False)
print("[info] train %d (augmented) | inner_val %d | steps/epoch %d"
      % (train_gen.samples, val_gen.samples, len(train_gen)), flush=True)
print("[info] augmentation: %s" % AUG, flush=True)
print("[info] test set (%d) is NOT loaded here" % C.EXPECTED_COUNTS["test"], flush=True)

METRICS = ["accuracy",
           tf.keras.metrics.Precision(name="precision"),
           tf.keras.metrics.Recall(name="recall"),
           tf.keras.metrics.AUC(name="auc")]

# ---- Model ----------------------------------------------------------------------------
base = tf.keras.applications.ResNet50(
    weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

x = tf.keras.layers.GlobalAveragePooling2D(name="gap_layer")(base.output)
x = tf.keras.layers.Dropout(0.4, name="drop_1")(x)
x = tf.keras.layers.Dense(256, activation="relu", name="dense_1")(x)
x = tf.keras.layers.Dropout(0.4, name="drop_2")(x)
out = tf.keras.layers.Dense(1, activation="sigmoid", name="classifier")(x)
model = tf.keras.models.Model(base.input, out, name="ResNet50_Malaria_Aug")

run = {
    "model": "resnet50_aug",
    "img_size": IMG_SIZE,
    "preprocessing": "resnet50.preprocess_input",
    "batch_size": BATCH,
    "seed": SEED,
    "augmentation": {k: str(v) for k, v in AUG.items()},
    "train_samples": int(train_gen.samples),
    "inner_val_samples": int(val_gen.samples),
    "total_params": int(model.count_params()),
    "backbone_layers": len(base.layers),
    "gradcam_layer": C.MODEL_REGISTRY["resnet50"]["gradcam_layer"],
}
print("[info] total params: {:,}".format(run["total_params"]), flush=True)
t_start = time.time()


def cb(csv_name, patience):
    return [
        EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        CSVLogger(os.path.join(C.REPORTS_DIR, csv_name)),
    ]


# ---- Stage 1: head only ---------------------------------------------------------------
# Two epochs, matching DenseNet. The point is only to stop the randomly-initialised head
# from pushing large gradients back into pretrained weights on the first full-tune step.
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=METRICS)
print("\n=== Stage 1: head only, backbone frozen (2 epochs @ lr 1e-3) ===", flush=True)
h1 = model.fit(train_gen, validation_data=val_gen, epochs=2,
               callbacks=cb("resnet50_aug_stage1.csv", 99), verbose=2)
run["stage1"] = {k: [float(v) for v in vals] for k, vals in h1.history.items()}

# ---- Stage 2: full fine-tune ----------------------------------------------------------
base.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="binary_crossentropy", metrics=METRICS)
n_tr = sum(1 for layer in base.layers if layer.trainable)
run["trainable_backbone_layers"] = int(n_tr)
print("\n=== Stage 2: FULL fine-tune (%d/%d backbone layers, up to 14 epochs @ lr 1e-4, "
      "patience 4) ===" % (n_tr, len(base.layers)), flush=True)
h = model.fit(train_gen, validation_data=val_gen, epochs=14,
              callbacks=cb("resnet50_aug_stage2.csv", 4), verbose=2)
run["history"] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
run["epochs_ran"] = len(h.history["loss"])

best = int(np.argmin(run["history"]["val_loss"]))
run["best_epoch"] = best + 1
run["best_val_loss"] = float(run["history"]["val_loss"][best])
run["best_val_accuracy"] = float(run["history"]["val_accuracy"][best])
run["elapsed_seconds"] = time.time() - t_start

# EarlyStopping restored the best weights, so this overwrites the checkpoint with the
# same weights -- saved explicitly anyway in case early stopping never fired.
model.save(MODEL_PATH)
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

print("\n[done] best epoch    : %d" % run["best_epoch"], flush=True)
print("[done] best val_loss : %.4f" % run["best_val_loss"], flush=True)
print("[done] best val_acc  : %.4f" % run["best_val_accuracy"], flush=True)
print("[done] elapsed       : %.1f min" % (run["elapsed_seconds"] / 60), flush=True)
print("[done] model  -> %s" % MODEL_PATH, flush=True)
print("[done] history-> %s" % HISTORY_JSON, flush=True)
