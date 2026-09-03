"""
Shared plumbing for the `final/` paper pipeline.

Everything in this folder scores models against ONE split and ONE set of conventions, so
those live here rather than being restated (and drifting) in six scripts:

  * the 72/8/20 three-way split, read from the pinned JSON rather than rebuilt;
  * the per-model input size / preprocessing / Grad-CAM target layer registry;
  * metric computation, bootstrap confidence intervals and the exact McNemar test;
  * one matplotlib style so every figure in the paper looks like it came from one paper.

Label convention throughout the repo, and therefore here: Parasitized = 0,
Uninfected = 1. The sigmoid output is P(Uninfected). A "missed infection" is a true
Parasitized image predicted Uninfected -- confusion_matrix[0][1] -- and is the clinically
expensive error. A "false alarm" is confusion_matrix[1][0].
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
SPLIT_JSON = os.path.join(ROOT, "new things", "reports", "splits.json")

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
FIGURES_DIR = os.path.join(HERE, "figures")
TABLES_DIR = os.path.join(HERE, "tables")
PROBS_DIR = os.path.join(HERE, "probs")
for _d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR, TABLES_DIR, PROBS_DIR):
    os.makedirs(_d, exist_ok=True)

CLASS_NAMES = ["Parasitized", "Uninfected"]
PARASITIZED, UNINFECTED = 0, 1
SPLIT_NAMES = ("train", "inner_val", "test")
EXPECTED_COUNTS = {"train": 19844, "inner_val": 2204, "test": 5510}
SEED = 42
BATCH = 64

# --------------------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------------------
# One row per model that appears in the paper. `prep` selects the input pipeline and must
# match what the model was TRAINED with -- feeding a densenet-preprocessed tensor to a
# rescale-trained CNN silently destroys its accuracy rather than raising.
#
# `gradcam_layer` is each model's last spatial feature map -- the standard Grad-CAM
# target. For CNN v1 that is the final Conv2D (16x16, taken before its max-pool, which is
# the higher-resolution of the two valid choices). For CNN v2 it is the SE-scaled output
# (8x8) rather than the raw conv, so the heatmap reflects the residual shortcut and the
# channel attention as well. For both backbones it is the final block output at 3x3, and
# that coarseness is a real limit on how precisely they can localise -- reported rather
# than glossed over in step4.
#
# `mc_dropout` marks models with Dropout layers live in the inference graph. All four
# qualify: the two custom CNNs by construction, and the two transfer backbones because
# the classification head added on top carries Dropout(0.4) twice.
MODEL_REGISTRY = {
    "cnn_v1": {
        "label": "Custom CNN v1",
        "short": "CNN v1",
        "file": "cnn_v1.keras",
        "img_size": 64,
        "prep": "rescale",
        "gradcam_layer": "conv_3",
        "mc_dropout": True,
        "family": "custom",
    },
    "cnn_v2": {
        "label": "Custom CNN v2 (residual + SE)",
        "short": "CNN v2",
        "file": "cnn_v2_aug.h5",
        "img_size": 64,
        "prep": "rescale",
        "gradcam_layer": "stage4_se_scale",
        "mc_dropout": True,
        "family": "custom",
    },
    "densenet121": {
        "label": "DenseNet121 (full fine-tune)",
        "short": "DenseNet121",
        "file": "densenet121_aug.h5",
        "img_size": 96,
        "prep": "densenet",
        "gradcam_layer": "relu",
        "mc_dropout": True,
        "family": "transfer",
    },
    "resnet50": {
        "label": "ResNet50 (full fine-tune)",
        "short": "ResNet50",
        "file": "resnet50_aug.keras",
        "img_size": 96,
        "prep": "resnet",
        "gradcam_layer": "conv5_block3_out",
        "mc_dropout": True,
        "family": "transfer",
        # Produced by final/train_resnet50.py rather than copied from an earlier
        # experiment, so "not on disk" means "that training run has not been done yet",
        # which is a legitimate state rather than a broken setup. Every step therefore
        # skips this row when the file is absent instead of failing the pipeline. The
        # three pre-existing ResNet50 checkpoints in Models/ are NOT substitutes -- see
        # train_resnet50.py for why they cannot appear in this comparison.
        "optional": True,
    },
}

# The ensemble is not a file on disk -- it is a weighted average of two members'
# probabilities. Weight and threshold are re-fit on inner_val by step2 and written to
# reports/; these are only the defaults carried over from the earlier run.
ENSEMBLE = {
    "label": "Ensemble (CNN v2 + DenseNet121)",
    "short": "Ensemble",
    "members": ["cnn_v2", "densenet121"],
    "default_weights": {"cnn_v2": 0.25, "densenet121": 0.75},
}

# Order used in every table and figure legend, so rows never shuffle between them.
PLOT_ORDER = ["cnn_v1", "cnn_v2", "resnet50", "densenet121", "ensemble"]

# Colour per model, fixed across all figures so a model keeps its identity everywhere.
#
# These five are not chosen by eye. They are steps from a categorical ramp, checked with
# the palette validator over ALL pairs (not just adjacent ones, because any two entries in
# a five-model legend can be confused): every pair clears the normal-vision separation
# floor, and the worst colour-vision-deficiency pair sits in the 6-8 band, which is
# permitted only alongside a secondary encoding. That secondary encoding is provided --
# every line chart also varies linestyle and marker per model (MODEL_LINESTYLES /
# MODEL_MARKERS below), every bar carries a direct value label, and tables/ is the
# table view. The amber step is marginally under 3:1 against white, which is the other
# reason the value labels are not optional.
MODEL_COLORS = {
    "cnn_v1": "#2a78d6",        # blue
    "cnn_v2": "#c98500",        # amber
    "resnet50": "#199e70",      # aqua
    "densenet121": "#4a3aa7",   # violet
    "ensemble": "#e34948",      # red
}

# Secondary encoding, so identity never rests on hue alone.
MODEL_LINESTYLES = {
    "cnn_v1": (0, (1, 1)),
    "cnn_v2": (0, (4, 1.5)),
    "resnet50": (0, (6, 1.5, 1, 1.5)),
    "densenet121": (0, (3, 1, 1, 1, 1, 1)),
    "ensemble": "solid",
}
MODEL_MARKERS = {
    "cnn_v1": "o", "cnn_v2": "s", "resnet50": "^", "densenet121": "D", "ensemble": "*",
}

# Triage zones use the reserved status palette rather than categorical slots: GREEN /
# YELLOW / RED are states, not series, and must never be mistaken for model identities.
ZONE_COLORS = {"GREEN": "#0ca30c", "YELLOW": "#fab219", "RED": "#d03b3b"}

# Single-hue sequential ramp for magnitude (confusion-matrix cells, agreement heatmaps).
# One hue, light to dark -- never a rainbow, which encodes false category boundaries.
SEQUENTIAL_HEX = ["#eef5fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                  "#2a78d6", "#256abf", "#184f95", "#0d366b"]

# Ink and rules, so text never wears a series colour.
INK, INK_MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("malaria_seq", SEQUENTIAL_HEX)


def display_name(key):
    if key == "ensemble":
        return ENSEMBLE["short"]
    return MODEL_REGISTRY[key]["short"]


# --------------------------------------------------------------------------------------
# Split loading
# --------------------------------------------------------------------------------------
def _remap(path):
    """Re-root a stored Windows absolute path onto the current DATA_DIR.

    The JSON was written on the host, so its paths are drive-letter rooted and
    backslash-separated. Inside the container the repo is bind-mounted at /work. Keeping
    everything from the `cell_images` component onward makes the same JSON resolve in
    both places without maintaining two copies.
    """
    parts = path.replace("\\", "/").split("/")
    try:
        i = len(parts) - 1 - parts[::-1].index("cell_images")
    except ValueError:
        raise ValueError("path has no 'cell_images' component: %r" % path)
    return os.path.join(DATA_DIR, *parts[i + 1:])


def load_splits(verify_files=False):
    """Return {'train'|'inner_val'|'test': {'files', 'labels'}} for the pinned 72/8/20 split.

    The split is read, never rebuilt. `new things/reports/splits.json` pins one specific
    assignment of all 27,558 images and every clean-eval number in the project is quoted
    against it; regenerating under a different Keras version could reorder it, and a model
    scored on a slightly different 5,510 images would not be comparable to the rows it
    exists to sit next to.
    """
    if not os.path.exists(SPLIT_JSON):
        raise FileNotFoundError("%s not found (produced by `new things/splits.py`)" % SPLIT_JSON)

    with open(SPLIT_JSON) as f:
        raw = json.load(f)

    assert raw["class_indices"] == {"Parasitized": 0, "Uninfected": 1}, \
        "unexpected class_indices %s" % raw["class_indices"]

    splits = {}
    for name in SPLIT_NAMES:
        files = [_remap(p) for p in raw[name]["files"]]
        labels = [int(y) for y in raw[name]["labels"]]
        assert len(files) == EXPECTED_COUNTS[name], \
            "%s: expected %d images, got %d" % (name, EXPECTED_COUNTS[name], len(files))
        splits[name] = {"files": files, "labels": labels}

    # Leakage check. Cheap next to anything else here, and the whole value of this split
    # is that the test set is untouched -- so it is checked rather than trusted.
    sets = {n: set(splits[n]["files"]) for n in SPLIT_NAMES}
    for a, b in (("train", "inner_val"), ("train", "test"), ("inner_val", "test")):
        overlap = sets[a] & sets[b]
        assert not overlap, "%d images shared between %s and %s" % (len(overlap), a, b)

    if verify_files:
        missing = [p for n in SPLIT_NAMES for p in splits[n]["files"] if not os.path.exists(p)]
        assert not missing, "%d split images missing under %s; first: %s" % (
            len(missing), DATA_DIR, missing[0] if missing else "")

    splits["class_names"] = CLASS_NAMES
    splits["seed"] = raw.get("seed", SEED)
    return splits


def as_dataframe(split):
    """flow_from_dataframe wants absolute paths plus string class labels."""
    import pandas as pd
    return pd.DataFrame({
        "filename": split["files"],
        "class": [CLASS_NAMES[y] for y in split["labels"]],
    })


# --------------------------------------------------------------------------------------
# Preprocessing / inference
# --------------------------------------------------------------------------------------
def preprocess_fn(prep):
    """Return f(float array in [0,255]) -> model-ready array, matching training."""
    if prep == "rescale":
        return lambda a: a / 255.0
    if prep == "densenet":
        from tensorflow.keras.applications.densenet import preprocess_input
        return preprocess_input
    if prep == "resnet":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        return preprocess_input
    raise ValueError("unknown preprocessing %r" % prep)


def datagen_kwargs(prep, transform=None):
    """ImageDataGenerator kwargs for `prep`, optionally with a TTA transform applied first.

    The dihedral flips commute with per-pixel scaling, so composing them inside
    `preprocessing_function` (which runs before `rescale`) is equivalent to applying them
    to the final tensor -- which is why the rescale branch can keep using `rescale`.
    """
    if prep == "rescale":
        if transform is None:
            return {"rescale": 1.0 / 255}
        return {"preprocessing_function": transform, "rescale": 1.0 / 255}
    fn = preprocess_fn(prep)
    if transform is None:
        return {"preprocessing_function": fn}
    return {"preprocessing_function": lambda a, t=transform: fn(t(a))}


# The 4 dihedral views used for test-time augmentation. Cell patches have no canonical
# orientation, so a prediction should not depend on one; averaging over the group is a
# free variance reduction that costs 4x inference and no retraining.
TTA_VIEWS = {
    "identity": lambda a: a,
    "hflip": lambda a: a[:, ::-1],
    "vflip": lambda a: a[::-1],
    "hvflip": lambda a: a[::-1, ::-1],
}


def flow(df, img_size, prep, transform=None, batch=BATCH, shuffle=False):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    gen = ImageDataGenerator(**datagen_kwargs(prep, transform))
    return gen.flow_from_dataframe(
        df, directory=None, x_col="filename", y_col="class", classes=CLASS_NAMES,
        class_mode="binary", target_size=(img_size, img_size), batch_size=batch,
        shuffle=shuffle, seed=SEED, validate_filenames=False)


def predict_all_views(model, df, img_size, prep, verbose=0):
    """Return (4, N) probabilities, one row per dihedral view, in TTA_VIEWS order."""
    out = []
    for _name, fn in TTA_VIEWS.items():
        g = flow(df, img_size, prep, transform=fn)
        out.append(model.predict(g, verbose=verbose).flatten())
    return np.stack(out)


def load_images(paths, img_size, prep):
    """Load a small list of images as one preprocessed batch (for XAI, not bulk scoring).

    Returns (raw_uint8_scale_float, preprocessed) so the caller can display the original
    alongside whatever the model actually consumed.
    """
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    raw = np.stack([img_to_array(load_img(p, target_size=(img_size, img_size))) for p in paths])
    return raw, preprocess_fn(prep)(raw.copy())


def load_model(key, compile=False):
    """Load a registry model from final/models/ by key."""
    import tensorflow as tf
    path = os.path.join(MODELS_DIR, MODEL_REGISTRY[key]["file"])
    if not os.path.exists(path):
        raise FileNotFoundError("%s: %s not found -- run step1_collect_models.py" % (key, path))
    return tf.keras.models.load_model(path, compile=compile)


def configure_threads():
    """Use every core. These runs are CPU-only and inference-bound."""
    import tensorflow as tf
    n = os.cpu_count() or 8
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(n)
    return n


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def metrics_at(y, probs, thr=0.5):
    """Full metric block at one decision threshold.

    `sensitivity` is deliberately the PARASITIZED detection rate, not sklearn's positive
    class. Parasitized is label 0, so sklearn's `recall` reports the uninfected rate and
    would quietly invert the clinically important number.
    """
    from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                                 confusion_matrix, precision_score, recall_score,
                                 average_precision_score, matthews_corrcoef)
    y = np.asarray(y)
    probs = np.asarray(probs)
    pred = (probs >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tp_par, fn_par = int(cm[0][0]), int(cm[0][1])   # parasitized correct / missed
    fp_par, tn_par = int(cm[1][0]), int(cm[1][1])   # false alarm / uninfected correct
    div = lambda a, b: float(a / b) if b else 0.0
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, probs)),
        # AP is computed for the Parasitized class, so both label and score are inverted:
        # the model emits P(Uninfected) and the positive class here is Parasitized.
        "average_precision": float(average_precision_score(1 - y, 1.0 - probs)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "mcc": float(matthews_corrcoef(y, pred)),
        "precision_parasitized": div(tp_par, tp_par + fp_par),
        "recall_parasitized": div(tp_par, tp_par + fn_par),
        "precision_uninfected": div(tn_par, tn_par + fn_par),
        "recall_uninfected": div(tn_par, tn_par + fp_par),
        "sensitivity": div(tp_par, tp_par + fn_par),
        "specificity": div(tn_par, tn_par + fp_par),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "missed_infections": fn_par,
        "false_alarms": fp_par,
        "total_errors": fn_par + fp_par,
    }


def bootstrap_ci(y, probs, thr=0.5, n_boot=2000, seed=SEED):
    """Percentile bootstrap 95% CIs for accuracy and ROC-AUC.

    Resamples images, not predictions: the uncertainty being quantified is "would another
    5,510-image draw from this distribution rank the models the same way", and the point
    of reporting it is that gaps under roughly a point cannot be resolved at this n.
    """
    from sklearn.metrics import accuracy_score, roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    probs = np.asarray(probs)
    n = len(y)
    accs, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:      # degenerate resample, AUC undefined
            continue
        pb = probs[idx]
        accs.append(accuracy_score(yb, (pb >= thr).astype(int)))
        aucs.append(roc_auc_score(yb, pb))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"accuracy_ci95": q(accs), "roc_auc_ci95": q(aucs), "n_boot": len(accs)}


def mcnemar(y, probs_a, probs_b, thr_a=0.5, thr_b=0.5):
    """Exact McNemar test on the discordant pairs of two models' predictions.

    Uses the exact binomial rather than the chi-square approximation because the
    discordant counts here are small (tens), where the approximation is unreliable.
    """
    from scipy.stats import binomtest
    y = np.asarray(y)
    a_ok = (np.asarray(probs_a) >= thr_a).astype(int) == y
    b_ok = (np.asarray(probs_b) >= thr_b).astype(int) == y
    a_wins = int(np.sum(a_ok & ~b_ok))
    b_wins = int(np.sum(~a_ok & b_ok))
    n = a_wins + b_wins
    p = float(binomtest(a_wins, n, 0.5).pvalue) if n else 1.0
    return {"a_wins": a_wins, "b_wins": b_wins, "n_discordant": n, "p_value": p,
            "significant_at_05": bool(p < 0.05)}


def best_threshold(y, probs, lo=0.05, hi=0.96, step=0.01):
    """Accuracy-maximising threshold on a grid. Fit on inner_val only."""
    from sklearn.metrics import accuracy_score
    grid = np.arange(lo, hi, step)
    accs = [accuracy_score(y, (np.asarray(probs) >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(accs))]), float(np.max(accs))


def threshold_for_sensitivity(y, probs, target=0.98):
    """Smallest threshold reaching `target` Parasitized sensitivity.

    Raising the threshold pushes borderline cases toward Parasitized (label 0), so
    sensitivity is monotonically non-decreasing in it. Fit on inner_val only.
    """
    y = np.asarray(y)
    par = np.asarray(probs)[y == PARASITIZED]
    # sensitivity(t) = fraction of parasitized images scoring below t
    return float(np.quantile(par, target))


def expected_calibration_error(y, probs, n_bins=10):
    """ECE with equal-width confidence bins.

    Confidence is distance from 0.5 mapped onto [0.5, 1] and correctness is whether the
    argmax matched -- the standard top-label formulation, stated explicitly because the
    binning scheme is exactly what makes ECE values comparable or not across papers.
    """
    y = np.asarray(y)
    probs = np.asarray(probs)
    pred = (probs >= 0.5).astype(int)
    conf = np.where(pred == 1, probs, 1.0 - probs)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece, bins = 0.0, []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if not m.any():
            bins.append({"lo": float(lo), "hi": float(hi), "n": 0, "acc": None, "conf": None})
            continue
        acc_b, conf_b = float(correct[m].mean()), float(conf[m].mean())
        ece += (m.sum() / len(y)) * abs(acc_b - conf_b)
        bins.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                     "acc": acc_b, "conf": conf_b})
    return float(ece), bins


def brier_score(y, probs):
    """Mean squared error of the probability against the Uninfected indicator."""
    return float(np.mean((np.asarray(probs) - np.asarray(y)) ** 2))


# --------------------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError("not JSON serialisable: %s" % type(o))


def save_json(obj, name, where=REPORTS_DIR):
    path = os.path.join(where, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    print("[write] %s" % os.path.relpath(path, HERE))
    return path


def load_json(name, where=REPORTS_DIR):
    with open(os.path.join(where, name)) as f:
        return json.load(f)


def save_fig(fig, name, dpi=200):
    """Write a figure as both PNG (for the repo / README) and PDF (for LaTeX)."""
    import matplotlib.pyplot as plt
    png = os.path.join(FIGURES_DIR, name + ".png")
    pdf = os.path.join(FIGURES_DIR, name + ".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[fig]   figures/%s.png + .pdf" % name)


def save_table(text, name):
    path = os.path.join(TABLES_DIR, name)
    with open(path, "w") as f:
        f.write(text)
    print("[table] tables/%s" % name)
    return path


def apply_style():
    """One matplotlib style for every figure in the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def banner(text):
    print("\n" + "=" * 78 + "\n" + text + "\n" + "=" * 78, flush=True)


if __name__ == "__main__":
    s = load_splits(verify_files=True)
    total = 0
    for name in SPLIT_NAMES:
        yv = s[name]["labels"]
        n = len(yv)
        total += n
        p = sum(1 for v in yv if v == PARASITIZED)
        print("%-10s: %6d images (%4.1f%%)   Parasitized=%5d  Uninfected=%5d"
              % (name, n, n / 27558 * 100, p, n - p))
    print("%-10s: %6d images" % ("total", total))
    print("\ndata dir  : %s" % DATA_DIR)
    print("split json: %s" % SPLIT_JSON)
    print("no overlap between train / inner_val / test; all files present")
