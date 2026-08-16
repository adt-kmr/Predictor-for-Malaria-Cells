"""
DenseNet121, FULLY fine-tuned at 96x96 (plan.md Tier 1 #2).

This exists to avoid repeating the mistake that capped every ResNet50 attempt in this
repo at 65-81% accuracy, per plan.md section 3:

  Rule 1 - fine-tune fully, not just the last block. The best ResNet50 (81.3%) only
    unfroze `conv5_block`. Stage 2 here unfreezes the ENTIRE DenseNet121 backbone.

  Rule 2 - match resolution to the data, do not blindly upsample to 224x224. Measured
    on this CPU-only box (16 cores, no GPU) by new things/timing_benchmark.py:
        96x96  full fine-tune -> ~13.1 min/epoch train
        128x128 full fine-tune -> ~27.5 min/epoch train
    128px would put a 15-epoch run past 10 hours, so 96px is used: the low end of
    plan.md's suggested 96-128 range, 1.5x the CNN's native 64px, and the only
    tractable choice here. Cell patches are small anyway, so heavy upsampling mostly
    adds interpolation blur over the chromatin texture that carries the signal.

  Rule 3 - same 80/20 split and evaluation harness, so numbers stay comparable.
    The one deliberate difference from the CNN harness is preprocessing: DenseNet's
    ImageNet weights expect densenet.preprocess_input (torch-style /255 then per-channel
    mean/std normalisation), not a bare rescale=1./255. Feeding a pretrained backbone
    the wrong input distribution wastes the pretraining. The split itself is untouched
    (flow_from_directory's validation_split partitions the sorted per-class file list
    deterministically), so the val set is the same 5,510 images as every other model.

Two-stage schedule:
  Stage 1 - backbone frozen, train the new head only, 3 epochs @ lr 1e-3. Short, but it
    stops the randomly-initialised head from pushing large garbage gradients into the
    pretrained weights on the first steps of stage 2.
  Stage 2 - unfreeze everything, lr 1e-4, up to 15 epochs with EarlyStopping.

The head keeps GlobalAveragePooling2D (Grad-CAM parity) and Dropout (MC-Dropout parity)
so a winning model can be dropped into the existing XAI/uncertainty pipeline, per
plan.md rule 5.
"""
import os
import json
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

import numpy as np
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

IMG_SIZE = 96
BATCH = 32
STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 15
SEED = 42

MODEL_PATH = os.path.join(MODELS_DIR, "densenet121_model.h5")
HISTORY_JSON = os.path.join(REPORTS_DIR, "densenet121_history.json")
STAGE1_CSV = os.path.join(REPORTS_DIR, "densenet121_stage1.csv")
STAGE2_CSV = os.path.join(REPORTS_DIR, "densenet121_stage2.csv")

np.random.seed(SEED)
tf.random.set_seed(SEED)

print(f"[info] TF {tf.__version__} | cores {NUM_CORES} | GPUs {tf.config.list_physical_devices('GPU')}",
      flush=True)
print(f"[info] input {IMG_SIZE}x{IMG_SIZE} | batch {BATCH} | data {DATA_DIR}", flush=True)

# ---- Data ----
# preprocessing_function replaces rescale here (densenet's preprocess_input already
# divides by 255 internally); setting both would double-scale the inputs.
datagen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.2)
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

# ---- Model ----
base = tf.keras.applications.DenseNet121(
    weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

x = tf.keras.layers.GlobalAveragePooling2D(name="gap_layer")(base.output)
x = tf.keras.layers.Dropout(0.4, name="drop_1")(x)
x = tf.keras.layers.Dense(256, activation="relu", name="dense_1")(x)
x = tf.keras.layers.Dropout(0.4, name="drop_2")(x)
preds = tf.keras.layers.Dense(1, activation="sigmoid", name="classifier")(x)
model = tf.keras.models.Model(inputs=base.input, outputs=preds, name="DenseNet121_Malaria")

run = {
    "model": "DenseNet121_Malaria",
    "img_size": IMG_SIZE,
    "batch_size": BATCH,
    "seed": SEED,
    "preprocessing": "keras.applications.densenet.preprocess_input",
    "train_samples": int(train_gen.samples),
    "val_samples": int(val_gen.samples),
    "class_indices": train_gen.class_indices,
    "grad_cam_layer": "relu",  # DenseNet121's final activation, feeds gap_layer
    "augmentation": "none (matches v1 CNN harness)",
    "total_params": int(model.count_params()),
    "stage1": None,
    "stage2": None,
}
t_start = time.time()

# ---- Stage 1: frozen backbone, head only ----
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss="binary_crossentropy", metrics=METRICS)
print(f"\n=== Stage 1: head only, backbone frozen ({STAGE1_EPOCHS} epochs @ lr 1e-3) ===",
      flush=True)

t0 = time.time()
hist1 = model.fit(
    train_gen, validation_data=val_gen, epochs=STAGE1_EPOCHS, verbose=2,
    callbacks=[
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        CSVLogger(STAGE1_CSV),
    ],
)
stage1_elapsed = time.time() - t0
run["stage1"] = {
    "history": {k: [float(v) for v in vals] for k, vals in hist1.history.items()},
    "epochs_ran": len(hist1.history["loss"]),
    "elapsed_seconds": stage1_elapsed,
    "learning_rate": 1e-3,
    "trainable_backbone_layers": 0,
}
print(f"[info] Stage 1 done in {stage1_elapsed/60:.1f} min", flush=True)
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

# ---- Stage 2: unfreeze the ENTIRE backbone ----
base.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss="binary_crossentropy", metrics=METRICS)

trainable_layers = sum(1 for l in base.layers if l.trainable)
trainable_params = int(sum(int(tf.size(w)) for w in model.trainable_weights))
print(f"\n=== Stage 2: FULL fine-tune ({trainable_layers}/{len(base.layers)} backbone "
      f"layers trainable, {trainable_params:,} params, up to {STAGE2_EPOCHS} epochs @ lr 1e-4) ===",
      flush=True)

t0 = time.time()
hist2 = model.fit(
    train_gen, validation_data=val_gen, epochs=STAGE2_EPOCHS, verbose=2,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        CSVLogger(STAGE2_CSV),
    ],
)
stage2_elapsed = time.time() - t0
run["stage2"] = {
    "history": {k: [float(v) for v in vals] for k, vals in hist2.history.items()},
    "epochs_ran": len(hist2.history["loss"]),
    "elapsed_seconds": stage2_elapsed,
    "learning_rate": 1e-4,
    "trainable_backbone_layers": trainable_layers,
    "trainable_params": trainable_params,
}
print(f"[info] Stage 2 done in {stage2_elapsed/60:.1f} min", flush=True)

best_epoch = int(np.argmin(hist2.history["val_loss"]))
run["best_epoch_stage2"] = best_epoch + 1
run["best_val_loss"] = float(hist2.history["val_loss"][best_epoch])
run["best_val_accuracy"] = float(hist2.history["val_accuracy"][best_epoch])
run["total_elapsed_seconds"] = time.time() - t_start

model.save(MODEL_PATH)
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

print(f"\n[done] best stage-2 epoch: {run['best_epoch_stage2']}", flush=True)
print(f"[done] best val_loss     : {run['best_val_loss']:.4f}", flush=True)
print(f"[done] best val_acc      : {run['best_val_accuracy']:.4f}", flush=True)
print(f"[done] total time        : {run['total_elapsed_seconds']/60:.1f} min", flush=True)
print(f"[done] model  -> {MODEL_PATH}", flush=True)
print(f"[done] history-> {HISTORY_JSON}", flush=True)
