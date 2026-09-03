"""
Load the 72/8/20 three-way split that the CNN v2 / DenseNet121 augmented runs used.

The split itself is NOT rebuilt here. `new things/reports/splits.json` already pins one
specific assignment of all 27,558 images, and every clean-eval number in the project is
quoted against it. Regenerating would risk drift (a different Keras version could order
`flow_from_directory` differently), and a CNN v1 scored on a *slightly* different 5,510
images would not be comparable to the CNN v2 rows it exists to be compared against. So
the JSON is treated as the authority and only read.

The one transformation applied is path remapping. The JSON stores Windows absolute paths
(backslash-separated, rooted at the drive letter) because it was written on
the host. Training runs inside a Linux container where the repo is bind-mounted at
`/work`, so those paths do not resolve. Everything from the `cell_images` component
onward is kept and re-rooted onto wherever the dataset actually lives now, which makes
the same JSON work unchanged on the host and in the container.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
SPLIT_JSON = os.path.join(ROOT, "new things", "reports", "splits.json")

CLASS_NAMES = ["Parasitized", "Uninfected"]   # index 0 / 1, matches class_indices
SPLIT_NAMES = ("train", "inner_val", "test")

# What the split must look like. Asserted on every load: a silently truncated or
# regenerated JSON would invalidate the comparison without raising anything.
EXPECTED_COUNTS = {"train": 19844, "inner_val": 2204, "test": 5510}


def _remap(path):
    """Re-root a stored absolute path onto the current DATA_DIR."""
    parts = path.replace("\\", "/").split("/")
    try:
        i = len(parts) - 1 - parts[::-1].index("cell_images")
    except ValueError:
        raise ValueError(f"path has no 'cell_images' component: {path!r}")
    return os.path.join(DATA_DIR, *parts[i + 1:])


def load_splits(verify_files=False):
    """Return {'train'|'inner_val'|'test': {'files': [...], 'labels': [...]}} + metadata."""
    if not os.path.exists(SPLIT_JSON):
        raise FileNotFoundError(
            f"{SPLIT_JSON} not found. It is produced by `new things/splits.py`; run "
            "`python 'new things/splits.py'` to regenerate it (note that a regenerated "
            "split may not match the one the published CNN v2 numbers were scored on).")

    with open(SPLIT_JSON) as f:
        raw = json.load(f)

    assert raw["class_indices"] == {"Parasitized": 0, "Uninfected": 1}, \
        f"unexpected class_indices {raw['class_indices']}"

    splits = {}
    for name in SPLIT_NAMES:
        files = [_remap(p) for p in raw[name]["files"]]
        labels = [int(y) for y in raw[name]["labels"]]
        assert len(files) == EXPECTED_COUNTS[name], \
            f"{name}: expected {EXPECTED_COUNTS[name]} images, got {len(files)}"
        splits[name] = {"files": files, "labels": labels}

    # Leakage check. Cheap relative to a training run, and the entire point of this
    # split is that the test set is untouched -- so it is checked rather than trusted.
    sets = {n: set(splits[n]["files"]) for n in SPLIT_NAMES}
    for a, b in (("train", "inner_val"), ("train", "test"), ("inner_val", "test")):
        overlap = sets[a] & sets[b]
        assert not overlap, f"{len(overlap)} images shared between {a} and {b}"

    if verify_files:
        missing = [p for n in SPLIT_NAMES for p in splits[n]["files"] if not os.path.exists(p)]
        assert not missing, (f"{len(missing)} split images not found on disk under "
                             f"{DATA_DIR}; first: {missing[0]}")

    splits["class_names"] = CLASS_NAMES
    splits["seed"] = raw["seed"]
    return splits


def as_dataframe(split):
    """flow_from_dataframe wants absolute paths plus string class labels."""
    import pandas as pd
    return pd.DataFrame({
        "filename": split["files"],
        "class": [CLASS_NAMES[y] for y in split["labels"]],
    })


if __name__ == "__main__":
    s = load_splits(verify_files=True)
    total = 0
    for name in SPLIT_NAMES:
        y = s[name]["labels"]
        n = len(y)
        total += n
        p = sum(1 for v in y if v == 0)
        print(f"{name:10s}: {n:6,d} images ({n/27558*100:4.1f}%)   "
              f"Parasitized={p:5,d}  Uninfected={n-p:5,d}")
    print(f"{'total':10s}: {total:6,d} images")
    print(f"\ndata dir  : {DATA_DIR}")
    print(f"split json: {SPLIT_JSON}")
    print("no overlap between train / inner_val / test, all files present on disk")
