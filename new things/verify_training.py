"""
Sanity checks on the trained models. Answers "were these actually trained properly?"
with evidence rather than assertion.

Checks:
  1. Train/val overlap  - no image may appear in both splits (would inflate everything).
  2. Split identity     - the 64px and 96px generators must select the SAME val images,
                          otherwise the four models are not being compared on one set.
  3. Reload fidelity    - a freshly loaded model must reproduce its reported accuracy.
  4. Prediction health  - probabilities must be spread out, not collapsed to one class
                          or piled on 0.5 (either would mean the model never learned).
  5. Label shuffle test - the same model scored against shuffled labels must collapse to
                          ~50%. If it does not, the evaluation itself is broken.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")

def gen(img_size, prep, subset, shuffle=False):
    if prep == "densenet":
        dg = ImageDataGenerator(preprocessing_function=densenet_preprocess, validation_split=0.2)
    else:
        dg = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    return dg.flow_from_directory(DATA_DIR, target_size=(img_size, img_size), batch_size=32,
                                  class_mode="binary", subset=subset, shuffle=shuffle)

print("=" * 70)
print("CHECK 1 & 2: split integrity")
print("=" * 70)
tr64 = gen(64, "rescale", "training")
va64 = gen(64, "rescale", "validation")
va96 = gen(96, "densenet", "validation")

tr_files = set(tr64.filepaths)
va_files = set(va64.filepaths)
overlap = tr_files & va_files
print(f"train images          : {len(tr_files)}")
print(f"val images            : {len(va_files)}")
print(f"TRAIN/VAL OVERLAP     : {len(overlap)}   {'<-- OK (no leakage)' if not overlap else '<-- LEAKAGE!'}")
print(f"64px vs 96px val sets identical: {va64.filepaths == va96.filepaths}")
print(f"val class balance     : {np.bincount(va64.classes)}  (Parasitized, Uninfected)")

print()
print("=" * 70)
print("CHECK 3, 4, 5: per-model behaviour")
print("=" * 70)
SPECS = [
    ("Custom CNN v2", os.path.join(HERE, "models", "custom_cnn_v2_model.h5"), 64, "rescale", 0.9564),
    ("DenseNet121", os.path.join(HERE, "models", "densenet121_model.h5"), 96, "densenet", 0.9577),
]

rng = np.random.default_rng(0)
for label, path, size, prep, reported in SPECS:
    g = gen(size, prep, "validation")
    y = g.classes
    m = tf.keras.models.load_model(path, compile=False)
    p = m.predict(g, verbose=0).flatten()
    acc = accuracy_score(y, (p > 0.5).astype(int))

    shuffled = rng.permutation(y)
    acc_shuf = accuracy_score(shuffled, (p > 0.5).astype(int))

    frac_confident = float(((p < 0.1) | (p > 0.9)).mean())
    print(f"\n{label}")
    print(f"  reported accuracy   : {reported:.4f}")
    print(f"  reloaded accuracy   : {acc:.4f}   {'<-- MATCH' if abs(acc-reported) < 1e-3 else '<-- MISMATCH!'}")
    print(f"  predicted positives : {int((p > 0.5).sum())} / {len(p)}  (true: {int(y.sum())})")
    print(f"  prob min/mean/max   : {p.min():.4f} / {p.mean():.4f} / {p.max():.4f}")
    print(f"  confident (<.1|>.9) : {frac_confident*100:.1f}%")
    print(f"  vs SHUFFLED labels  : {acc_shuf:.4f}   {'<-- OK (collapses to chance)' if abs(acc_shuf-0.5) < 0.05 else '<-- SUSPICIOUS'}")
    tf.keras.backend.clear_session()

print("\n" + "=" * 70)
