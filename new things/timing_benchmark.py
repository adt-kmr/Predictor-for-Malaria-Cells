"""
Measure real per-step cost on this CPU-only box before committing to long runs.

Sizing the DenseNet121 run by guesswork is how the ResNet50 attempts burned ~3 hours
for a 81% model. This times a handful of real training steps for each candidate and
extrapolates to a full epoch, so the resolution and epoch budget are picked from
measurements instead of FLOP arithmetic.
"""
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import build_custom_cnn_v2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
BATCH = 32
N_STEPS = 8  # first step includes graph tracing, so it is dropped from the average


def make_gen(img_size):
    datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    return datagen.flow_from_directory(
        DATA_DIR, target_size=(img_size, img_size), batch_size=BATCH,
        class_mode="binary", subset="training",
    )


def time_model(label, model, img_size):
    gen = make_gen(img_size)
    steps_per_epoch = len(gen)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy"])

    model.fit(gen, steps_per_epoch=1, epochs=1, verbose=0)  # warm up / trace
    t0 = time.time()
    model.fit(gen, steps_per_epoch=N_STEPS, epochs=1, verbose=0)
    elapsed = time.time() - t0

    per_step = elapsed / N_STEPS
    epoch_min = per_step * steps_per_epoch / 60
    trainable = sum(int(tf.size(w)) for w in model.trainable_weights)
    print(f"\n[{label}]")
    print(f"  input           : {img_size}x{img_size}, batch {BATCH}")
    print(f"  trainable params: {trainable:,}")
    print(f"  per step        : {per_step:.2f}s  ({steps_per_epoch} steps/epoch)")
    print(f"  train epoch est : {epoch_min:.1f} min  (+ ~{epoch_min*0.15:.1f} min validation)")
    print(f"  20-epoch est    : {epoch_min*1.15*20/60:.1f} hours", flush=True)
    return epoch_min


def densenet(img_size, full_finetune):
    base = tf.keras.applications.DenseNet121(
        weights="imagenet", include_top=False, input_shape=(img_size, img_size, 3))
    base.trainable = full_finetune
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.models.Model(base.input, out)


print(f"[info] TF {tf.__version__}, cores {NUM_CORES}, GPUs {tf.config.list_physical_devices('GPU')}",
      flush=True)

time_model("Custom CNN v2 @ 64px (from scratch)", build_custom_cnn_v2((64, 64, 3)), 64)
time_model("DenseNet121 @ 96px (FULL fine-tune)", densenet(96, True), 96)
time_model("DenseNet121 @ 128px (FULL fine-tune)", densenet(128, True), 128)
