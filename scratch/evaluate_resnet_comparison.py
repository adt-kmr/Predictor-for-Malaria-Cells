"""
Compare the original demo ResNet50 model (Models/resnet50_model.h5, 3 epochs,
no callbacks) against the newly, properly retrained one
(Models/resnet50_model_retrained.h5) on the same held-out validation split,
mirroring the evaluation approach in Notebooks/03_Evaluation.ipynb.
"""
import os
import json

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, accuracy_score
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "cell_images")
MODELS_DIR = os.path.join(ROOT, "Models")
REPORTS_DIR = os.path.join(ROOT, "reports")

OLD_MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_model.h5")
NEW_MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_model_retrained.h5")

datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(64, 64), batch_size=32, class_mode="binary", subset="validation", shuffle=False
)
true_labels = val_gen.classes
print(f"[info] class_indices: {val_gen.class_indices}")
print(f"[info] val samples: {val_gen.samples}")

def evaluate(model_path, name):
    print(f"\n[info] Evaluating {name}: {model_path}")
    model = tf.keras.models.load_model(model_path)
    val_gen.reset()
    preds = model.predict(val_gen, verbose=0).flatten()
    pred_labels = (preds > 0.5).astype(int)

    report = classification_report(true_labels, pred_labels, target_names=["Parasitized", "Uninfected"], output_dict=True)
    cm = confusion_matrix(true_labels, pred_labels)
    fpr, tpr, _ = roc_curve(true_labels, preds)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(true_labels, preds)
    acc = accuracy_score(true_labels, pred_labels)

    return {
        "name": name,
        "model_path": model_path,
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "roc_auc": roc_auc,
        "pr_precision": precision.tolist(),
        "pr_recall": recall.tolist(),
        "raw_preds": preds.tolist(),
        "pred_labels": pred_labels.tolist(),
    }

old_result = evaluate(OLD_MODEL_PATH, "Old ResNet50 (3-epoch demo)")
new_result = evaluate(NEW_MODEL_PATH, "New ResNet50 (properly retrained)")

out = {
    "true_labels": true_labels.tolist(),
    "filepaths": val_gen.filepaths,
    "old": old_result,
    "new": new_result,
}

out_path = os.path.join(REPORTS_DIR, "resnet_comparison_results.json")
with open(out_path, "w") as f:
    json.dump(out, f)

print(f"\n[done] Saved comparison results to {out_path}")
print(f"[summary] Old accuracy: {old_result['accuracy']:.4f}  AUC: {old_result['roc_auc']:.4f}")
print(f"[summary] New accuracy: {new_result['accuracy']:.4f}  AUC: {new_result['roc_auc']:.4f}")
