"""
Three-way ResNet50 comparison on the same held-out validation split:
  1. old  = Models/resnet50_model.h5           (3-epoch demo, 64x64, frozen)
  2. mid  = Models/resnet50_model_retrained.h5  (30-epoch retrain, 64x64, frozen)
  3. new  = Models/resnet50_model_finetuned.h5  (160x160, frozen head + fine-tuned conv5_block)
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

MODEL_SPECS = [
    ("old", os.path.join(MODELS_DIR, "resnet50_model.h5"), "Old ResNet50 (3-epoch demo, 64x64)", 64),
    ("mid", os.path.join(MODELS_DIR, "resnet50_model_retrained.h5"), "Retrained ResNet50 (30 epochs, 64x64, frozen)", 64),
    ("new", os.path.join(MODELS_DIR, "resnet50_model_finetuned.h5"), "Fine-tuned ResNet50 (160x160, conv5 unfrozen)", 160),
]

def evaluate(model_path, name, img_size):
    print(f"\n[info] Evaluating {name}: {model_path} @ {img_size}x{img_size}")
    datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    val_gen = datagen.flow_from_directory(
        DATA_DIR, target_size=(img_size, img_size), batch_size=32,
        class_mode="binary", subset="validation", shuffle=False
    )
    true_labels = val_gen.classes
    model = tf.keras.models.load_model(model_path)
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
        "img_size": img_size,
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
        "true_labels": true_labels.tolist(),
        "filepaths": val_gen.filepaths,
    }

results = {}
for key, path, name, size in MODEL_SPECS:
    results[key] = evaluate(path, name, size)

out_path = os.path.join(REPORTS_DIR, "resnet_three_way_comparison.json")
with open(out_path, "w") as f:
    json.dump(results, f)

print(f"\n[done] Saved comparison results to {out_path}")
for key, path, name, size in MODEL_SPECS:
    r = results[key]
    print(f"[summary] {name}: accuracy={r['accuracy']:.4f}  AUC={r['roc_auc']:.4f}")
