"""
Proper ResNet50 transfer-learning training run for the malaria cell classifier.

Mirrors the architecture and data pipeline used in Notebooks/02_Model_Training.ipynb
(cell 6: frozen ResNet50 base + GAP + Dense(256) + Dense(1) sigmoid head, Adam lr=1e-3,
same ImageDataGenerator setup on cell_images/), but trains it "properly" this time:
real epochs with EarlyStopping/ModelCheckpoint/ReduceLROnPlateau instead of a fixed
3-epoch demo run, and the full training history is recorded (not mocked).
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

NEW_MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_model_retrained.h5")
HISTORY_CSV = os.path.join(REPORTS_DIR, "resnet_retrain_history.csv")
HISTORY_JSON = os.path.join(REPORTS_DIR, "resnet_retrain_history.json")

print(f"[info] CPU cores detected: {NUM_CORES}", flush=True)
print(f"[info] TF version: {tf.__version__}", flush=True)
print(f"[info] GPUs visible: {tf.config.list_physical_devices('GPU')}", flush=True)

# ---- Data (same pipeline as notebook 02 / 03: 64x64, batch 32, 80/20 split) ----
datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
train_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(64, 64), batch_size=32, class_mode="binary", subset="training"
)
val_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(64, 64), batch_size=32, class_mode="binary", subset="validation"
)
print(f"[info] class_indices: {train_gen.class_indices}", flush=True)
print(f"[info] train samples: {train_gen.samples}, val samples: {val_gen.samples}", flush=True)

# ---- Model (identical architecture to the original notebook cell) ----
base_resnet = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=(64, 64, 3))
base_resnet.trainable = False

x = base_resnet.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
preds = tf.keras.layers.Dense(1, activation="sigmoid")(x)

resnet_model = tf.keras.models.Model(inputs=base_resnet.input, outputs=preds)
resnet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
             tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")],
)
resnet_model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint(NEW_MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    CSVLogger(HISTORY_CSV),
]

print("\n--- Training Transfer Learning ResNet50 (proper full run) ---", flush=True)
t0 = time.time()
history = resnet_model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30,
    callbacks=callbacks,
)
elapsed = time.time() - t0
print(f"[info] Training finished in {elapsed/60:.1f} minutes", flush=True)

# Ensure the best-weights model is saved (ModelCheckpoint already does this, but just in case
# EarlyStopping restored best weights in-memory without a final checkpoint write)
resnet_model.save(NEW_MODEL_PATH)

with open(HISTORY_JSON, "w") as f:
    json.dump({"history": history.history, "elapsed_seconds": elapsed, "epochs_ran": len(history.history["loss"])}, f, indent=2)

print(f"[done] Saved retrained model to {NEW_MODEL_PATH}", flush=True)
print(f"[done] Saved history to {HISTORY_CSV} and {HISTORY_JSON}", flush=True)
