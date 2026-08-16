import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")

BATCH = 16
datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
train_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(224, 224), batch_size=BATCH, class_mode="binary", subset="training"
)
print(f"train samples: {train_gen.samples}, steps/epoch: {len(train_gen)}")

base_resnet = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base_resnet.trainable = False
x = base_resnet.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
preds = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.models.Model(inputs=base_resnet.input, outputs=preds)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

N_STEPS = 10
t0 = time.time()
model.fit(train_gen, steps_per_epoch=N_STEPS, epochs=1, verbose=1)
elapsed = time.time() - t0
per_step = elapsed / N_STEPS
steps_per_epoch = len(train_gen)
print(f"\n[timing] {N_STEPS} steps took {elapsed:.1f}s -> {per_step:.2f}s/step")
print(f"[timing] estimated full epoch ({steps_per_epoch} steps, batch={BATCH}): {per_step*steps_per_epoch/60:.1f} minutes")
