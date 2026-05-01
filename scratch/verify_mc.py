import tensorflow as tf
import numpy as np
import cv2
import sys
import os

# Add src to path
sys.path.append('src')
from mc_dropout import mc_dropout_predict, classify_prediction

MODEL_PATH = "Models/best_model.h5"
UNINFECTED_IMG = "cell_images/Uninfected/C100P61ThinF_IMG_20150918_144104_cell_128.png"
PARASITIZED_IMG = "cell_images/Parasitized/C100P61ThinF_IMG_20150918_144104_cell_162.png"

model = tf.keras.models.load_model(MODEL_PATH)

def test_mc(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    mean_pred, uncertainty = mc_dropout_predict(model, img, n_passes=50)
    # Get rid of emojis for terminal print
    label, conf = classify_prediction(mean_pred[0])
    label_clean = label.encode('ascii', 'ignore').decode('ascii')
    return label_clean, conf, mean_pred[0][0], uncertainty[0][0]

print("Testing Uninfected:")
print(test_mc(UNINFECTED_IMG))

print("\nTesting Parasitized:")
print(test_mc(PARASITIZED_IMG))
