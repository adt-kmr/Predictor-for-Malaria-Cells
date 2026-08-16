"""
ResNet50 transfer learning done properly: fixes the input-resolution mismatch in the
original demo (Models/resnet50_model.h5, trained at 64x64 for 3 epochs) and the first
retrain attempt (Models/resnet50_model_retrained.h5, trained at 64x64 for 30 epochs,
capped at ~70.8% val accuracy).

Root cause of the cap: ResNet50's stem (7x7 stride-2 conv + stride-2 maxpool) plus its
4 stride-2 stages downsample by 32x total. At 64x64 input, the feature map feeding
GlobalAveragePooling2D is only 2x2 -- almost all spatial detail is destroyed before the
ImageNet-pretrained filters (tuned for 224x224 natural images) can use it.

This script:
  1. Retrains at 160x160 (compromise between ResNet50's native 224x224 and CPU training
     time -- ~5x5 final feature map instead of 2x2, ~2.5x faster per epoch than 224x224
     on this CPU-only machine).
  2. Stage 1: frozen backbone, train GAP + Dense(256) + Dense(1) head only.
  3. Stage 2: unfreeze the last residual block (conv5_block*) and fine-tune end-to-end
     at a low learning rate, standard transfer-learning practice.
"""
import os
import json
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
MODELS_DIR = os.path.join(ROOT, "Models")
REPORTS_DIR = os.path.join(ROOT, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

IMG_SIZE = 160
BATCH = 32
MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_model_finetuned.h5")
HISTORY_JSON = os.path.join(REPORTS_DIR, "resnet_finetune_history.json")

print(f"[info] CPU cores detected: {NUM_CORES}", flush=True)
print(f"[info] TF version: {tf.__version__}", flush=True)
print(f"[info] GPUs visible: {tf.config.list_physical_devices('GPU')}", flush=True)
print(f"[info] image size: {IMG_SIZE}x{IMG_SIZE}, batch: {BATCH}", flush=True)

# ---- Data ----
datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
train_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, class_mode="binary", subset="training"
)
val_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, class_mode="binary", subset="validation"
)
print(f"[info] class_indices: {train_gen.class_indices}", flush=True)
print(f"[info] train samples: {train_gen.samples}, val samples: {val_gen.samples}", flush=True)

METRICS = ["accuracy", tf.keras.metrics.Precision(name="precision"),
           tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")]

# ---- Model ----
base_resnet = tf.keras.applications.ResNet50(weights="imagenet", include_top=False,
                                              input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_resnet.trainable = False

x = base_resnet.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
preds = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.models.Model(inputs=base_resnet.input, outputs=preds)

full_history = {"stage1": None, "stage2": None}
t_start = time.time()

# ---- Stage 1: frozen backbone, train head ----
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss="binary_crossentropy", metrics=METRICS)
model.summary()

print("\n--- Stage 1: training head (frozen ResNet50 backbone) ---", flush=True)
stage1_csv = os.path.join(REPORTS_DIR, "resnet_finetune_stage1.csv")
callbacks1 = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    CSVLogger(stage1_csv),
]
t0 = time.time()
hist1 = model.fit(train_gen, validation_data=val_gen, epochs=15, callbacks=callbacks1)
stage1_elapsed = time.time() - t0
print(f"[info] Stage 1 finished in {stage1_elapsed/60:.1f} minutes", flush=True)
full_history["stage1"] = {"history": hist1.history, "elapsed_seconds": stage1_elapsed,
                           "epochs_ran": len(hist1.history["loss"])}

with open(HISTORY_JSON, "w") as f:
    json.dump(full_history, f, indent=2)

# ---- Stage 2: unfreeze last residual block, fine-tune end-to-end ----
for layer in base_resnet.layers:
    if layer.name.startswith("conv5_block"):
        layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss="binary_crossentropy", metrics=METRICS)
trainable_count = sum(1 for l in base_resnet.layers if l.trainable)
print(f"\n--- Stage 2: fine-tuning (unfroze {trainable_count} layers in conv5_block*) ---", flush=True)

stage2_csv = os.path.join(REPORTS_DIR, "resnet_finetune_stage2.csv")
callbacks2 = [
    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    CSVLogger(stage2_csv),
]
t0 = time.time()
hist2 = model.fit(train_gen, validation_data=val_gen, epochs=10, callbacks=callbacks2)
stage2_elapsed = time.time() - t0
print(f"[info] Stage 2 finished in {stage2_elapsed/60:.1f} minutes", flush=True)
full_history["stage2"] = {"history": hist2.history, "elapsed_seconds": stage2_elapsed,
                           "epochs_ran": len(hist2.history["loss"])}

total_elapsed = time.time() - t_start
full_history["total_elapsed_seconds"] = total_elapsed
full_history["img_size"] = IMG_SIZE
full_history["batch_size"] = BATCH

model.save(MODEL_PATH)

with open(HISTORY_JSON, "w") as f:
    json.dump(full_history, f, indent=2)

print(f"\n[done] Total training time: {total_elapsed/60:.1f} minutes", flush=True)
print(f"[done] Saved model to {MODEL_PATH}", flush=True)
print(f"[done] Saved history to {HISTORY_JSON}", flush=True)
