import tensorflow as tf
import numpy as np
import cv2
import os

MODEL_PATH = "Models/best_model.h5"
UNINFECTED_IMG = "cell_images/Uninfected/C100P61ThinF_IMG_20150918_144104_cell_128.png"

model = tf.keras.models.load_model(MODEL_PATH)

img = cv2.imread(UNINFECTED_IMG)
img = cv2.resize(img, (64, 64))
img = img / 255.0
img = np.expand_dims(img, axis=0)

print("Standard prediction (training=False):")
print(model(img, training=False).numpy()[0][0])

print("\nMC prediction (training=True) - Default:")
print(model(img, training=True).numpy()[0][0])

# Try setting BN layers to non-trainable
for layer in model.layers:
    if "batch_normalization" in layer.name or isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("\nMC prediction (training=True) - BN.trainable=False:")
print(model(img, training=True).numpy()[0][0])
