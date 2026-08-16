"""
Evaluate Custom CNN v2 and DenseNet121 against the existing baselines on the SAME
held-out validation split, so every number is directly comparable (plan.md rule 3).

Follows the pattern of scratch/evaluate_resnet_three_way.py: identical 80/20
validation_split, shuffle=False, batch 32. Each model declares its own input size and
preprocessing, because DenseNet needs densenet.preprocess_input while the custom CNNs
were trained on a bare rescale=1./255 -- evaluating a model under preprocessing it was
not trained with would understate it badly.

Reports accuracy, ROC-AUC, F1, and the confusion matrix (plan.md rule 4), plus expected
calibration error since the project already tracks ECE (0.007 for the v1 CNN).
"""
import os
import json

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

from sklearn.metrics import (
    accuracy_score, auc, classification_report, confusion_matrix,
    precision_recall_curve, roc_curve, f1_score,
)
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
OLD_MODELS = os.path.join(ROOT, "Models")
NEW_MODELS = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

BATCH = 32
CLASS_NAMES = ["Parasitized", "Uninfected"]

# (key, path, label, img_size, preprocessing)
MODEL_SPECS = [
    ("cnn_v1", os.path.join(OLD_MODELS, "best_model.h5"),
     "Custom CNN v1 (baseline, 64px)", 64, "rescale"),
    ("cnn_v1_retrained", os.path.join(OLD_MODELS, "best_model_retrained.h5"),
     "Custom CNN v1 retrained (64px)", 64, "rescale"),
    ("cnn_v2", os.path.join(NEW_MODELS, "custom_cnn_v2_model.h5"),
     "Custom CNN v2 (residual+SE, from scratch, 64px)", 64, "rescale"),
    ("densenet121", os.path.join(NEW_MODELS, "densenet121_model.h5"),
     "DenseNet121 (full fine-tune, 96px)", 96, "densenet"),
]


def make_val_gen(img_size, preprocessing):
    if preprocessing == "densenet":
        datagen = ImageDataGenerator(preprocessing_function=densenet_preprocess,
                                     validation_split=0.2)
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    return datagen.flow_from_directory(
        DATA_DIR, target_size=(img_size, img_size), batch_size=BATCH,
        class_mode="binary", subset="validation", shuffle=False,
    )


def expected_calibration_error(y_true, probs, n_bins=10):
    """Standard binned ECE on the predicted-class confidence."""
    conf = np.where(probs >= 0.5, probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(int) == y_true).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate(key, path, label, img_size, preprocessing):
    print(f"\n[info] {label}\n       {path} @ {img_size}px / {preprocessing}", flush=True)
    val_gen = make_val_gen(img_size, preprocessing)
    y_true = val_gen.classes

    model = tf.keras.models.load_model(path, compile=False)
    probs = model.predict(val_gen, verbose=0).flatten()
    y_pred = (probs > 0.5).astype(int)

    fpr, tpr, _ = roc_curve(y_true, probs)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, probs)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)

    result = {
        "key": key,
        "name": label,
        "model_path": path,
        "img_size": img_size,
        "preprocessing": preprocessing,
        "n_val": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(auc(fpr, tpr)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_parasitized": float(report["Parasitized"]["f1-score"]),
        "f1_uninfected": float(report["Uninfected"]["f1-score"]),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "ece": expected_calibration_error(y_true, probs),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": report,
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "pr_precision": prec_curve.tolist(),
        "pr_recall": rec_curve.tolist(),
        "raw_preds": probs.tolist(),
        "pred_labels": y_pred.tolist(),
        "true_labels": y_true.tolist(),
    }
    print(f"       accuracy={result['accuracy']:.4f}  AUC={result['roc_auc']:.4f}  "
          f"F1={result['f1_macro']:.4f}  ECE={result['ece']:.4f}", flush=True)
    tf.keras.backend.clear_session()
    return result


results = {}
for key, path, label, size, prep in MODEL_SPECS:
    if not os.path.exists(path):
        print(f"[skip] {label}: not found at {path}", flush=True)
        continue
    results[key] = evaluate(key, path, label, size, prep)

out_json = os.path.join(REPORTS_DIR, "new_models_comparison.json")
with open(out_json, "w") as f:
    json.dump(results, f)

# ---- Markdown summary table ----
rows = ["| Model | Input | Accuracy | ROC-AUC | F1 (macro) | ECE |",
        "|---|---|---|---|---|---|"]
for key, _, label, size, _ in MODEL_SPECS:
    if key not in results:
        continue
    r = results[key]
    rows.append(f"| {label} | {size}px | {r['accuracy']*100:.2f}% | {r['roc_auc']:.4f} | "
                f"{r['f1_macro']:.4f} | {r['ece']:.4f} |")
table = "\n".join(rows)

summary_md = os.path.join(REPORTS_DIR, "new_models_comparison.md")
with open(summary_md, "w") as f:
    f.write("# Custom CNN v2 & DenseNet121 vs baselines\n\n")
    f.write(f"Evaluated on the same held-out 20% validation split "
            f"({next(iter(results.values()))['n_val']} images), `shuffle=False`.\n\n")
    f.write(table + "\n\n## Confusion matrices\n\n")
    f.write("Rows = true class, columns = predicted. Order: "
            f"{CLASS_NAMES}\n\n")
    for key, _, label, _, _ in MODEL_SPECS:
        if key not in results:
            continue
        cm = results[key]["confusion_matrix"]
        f.write(f"**{label}**\n\n```\n{cm[0]}\n{cm[1]}\n```\n\n")

print("\n" + table, flush=True)
print(f"\n[done] full results -> {out_json}", flush=True)
print(f"[done] summary      -> {summary_md}", flush=True)
