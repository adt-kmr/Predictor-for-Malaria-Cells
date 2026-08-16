"""
Three-way split: train / inner-val / test.

Why this exists: every earlier experiment in this repo trained on 80% and used the same
20% for early stopping, checkpoint selection AND final reporting. That is an optimistic
bias, and it becomes a real problem once you tune an ensemble weight or a decision
threshold -- those would be fit on the very set the result is quoted from.

Design:
  test      = the ORIGINAL 20% validation split (5,510 images), byte-for-byte the same
              images CNN v1, CNN v2, DenseNet121 and every ResNet50 were scored on. Kept
              untouched during training and tuning, so final numbers stay directly
              comparable to the existing table while actually being held out.
  train     = 90% of the original 80% training split (~19,843 images)
  inner_val = 10% of the original 80% training split (~2,205 images), stratified by class.
              Drives early stopping, threshold selection and ensemble weighting.

The original split is reproduced by asking flow_from_directory for it directly rather
than reimplementing its ordering, so there is no chance of drift.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
SPLIT_JSON = os.path.join(HERE, "reports", "splits.json")
CLASS_NAMES = ["Parasitized", "Uninfected"]
INNER_VAL_FRACTION = 0.10
SEED = 42


def build_splits(force=False):
    if os.path.exists(SPLIT_JSON) and not force:
        with open(SPLIT_JSON) as f:
            return json.load(f)

    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    dg = ImageDataGenerator(validation_split=0.2)
    outer_train = dg.flow_from_directory(
        DATA_DIR, target_size=(64, 64), batch_size=32, class_mode="binary",
        subset="training", shuffle=False)
    outer_test = dg.flow_from_directory(
        DATA_DIR, target_size=(64, 64), batch_size=32, class_mode="binary",
        subset="validation", shuffle=False)

    train_files = list(outer_train.filepaths)
    train_labels = list(outer_train.classes.tolist())
    test_files = list(outer_test.filepaths)
    test_labels = list(outer_test.classes.tolist())

    # Carve a stratified inner-val out of the outer training set only.
    rng = np.random.default_rng(SEED)
    tr_f, tr_y, iv_f, iv_y = [], [], [], []
    labels = np.array(train_labels)
    for cls in (0, 1):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * INNER_VAL_FRACTION))
        for i in idx[:n_val]:
            iv_f.append(train_files[i]); iv_y.append(int(labels[i]))
        for i in idx[n_val:]:
            tr_f.append(train_files[i]); tr_y.append(int(labels[i]))

    splits = {
        "class_names": CLASS_NAMES,
        "class_indices": outer_train.class_indices,
        "seed": SEED,
        "train": {"files": tr_f, "labels": tr_y},
        "inner_val": {"files": iv_f, "labels": iv_y},
        "test": {"files": test_files, "labels": test_labels},
    }

    os.makedirs(os.path.dirname(SPLIT_JSON), exist_ok=True)
    with open(SPLIT_JSON, "w") as f:
        json.dump(splits, f)
    return splits


def as_dataframe(split):
    """flow_from_dataframe wants a frame of absolute paths + string class labels."""
    import pandas as pd
    return pd.DataFrame({
        "filename": split["files"],
        "class": [CLASS_NAMES[y] for y in split["labels"]],
    })


if __name__ == "__main__":
    s = build_splits(force=True)
    for name in ("train", "inner_val", "test"):
        y = np.array(s[name]["labels"])
        print(f"{name:10s}: {len(y):6,d} images   Parasitized={int((y==0).sum()):5,d}  "
              f"Uninfected={int((y==1).sum()):5,d}")

    tr = set(s["train"]["files"]); iv = set(s["inner_val"]["files"]); te = set(s["test"]["files"])
    print(f"\noverlap train/inner_val : {len(tr & iv)}")
    print(f"overlap train/test      : {len(tr & te)}")
    print(f"overlap inner_val/test  : {len(iv & te)}")
    print(f"total distinct          : {len(tr | iv | te):,}")
