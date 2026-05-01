import tensorflow as tf
import numpy as np
import cv2
import os

MODEL_PATH = "Models/best_model.h5"
UNINFECTED_IMG = "cell_images/Uninfected/C100P61ThinF_IMG_20150918_144104_cell_128.png"
PARASITIZED_IMG = "cell_images/Parasitized/C100P61ThinF_IMG_20150918_144104_cell_162.png"

model = tf.keras.models.load_model(MODEL_PATH)

def get_pred(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img)
    return pred[0][0]

print(f"Prediction for Uninfected: {get_pred(UNINFECTED_IMG)}")
print(f"Prediction for Parasitized: {get_pred(PARASITIZED_IMG)}")
