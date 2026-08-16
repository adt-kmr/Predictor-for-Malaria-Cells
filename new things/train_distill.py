"""
Knowledge distillation: DenseNet121+aug (teacher) -> Custom CNN v2 (student).

Goal is a TINY model, not a better model. The student keeps CNN v2's architecture
exactly -- 1.35M params, 1.4 MB int8, 345 ms for a 50-pass MC-Dropout estimate -- and
tries to absorb some of the teacher's 96.57% accuracy and, more importantly, its
calibration. Plain CNN v2+aug collapses to 92.78% accuracy with 305 false alarms when
pushed to 98% sensitivity, because its probabilities are poorly calibrated in that
region. Soft targets carry the teacher's confidence structure, not just its decisions,
which is exactly what that failure needs.

Offline distillation: the teacher and student use different input sizes (96px vs 64px)
and different preprocessing (densenet.preprocess_input vs rescale), so feeding one batch
to both online would mean maintaining two pipelines and paying ~11.5 ms/img of teacher
inference every step. Instead the teacher scores the training set once, up front.

Teacher targets use 4-view TTA. That matters: the student trains on augmented (rotated,
flipped) views while the target was computed from the clean image, so the target should
be as orientation-invariant as possible. Averaging the 4 dihedral views gives a better
estimate of the true posterior than a single forward pass.

Loss = ALPHA * BCE(hard labels) + (1-ALPHA) * T^2 * BCE(temperature-softened teacher).
Early stopping monitors val_hard_bce -- plain BCE against true labels -- so the number is
directly comparable to every other run in this project rather than to a distillation loss
no other model was scored on.
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

NUM_CORES = os.cpu_count() or 16
tf.config.threading.set_intra_op_parallelism_threads(NUM_CORES)
tf.config.threading.set_inter_op_parallelism_threads(NUM_CORES)

import numpy as np
import pandas as pd
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splits import build_splits, as_dataframe, CLASS_NAMES
from model_v2 import build_custom_cnn_v2

MODELS_DIR = os.path.join(HERE, "models")
REPORTS_DIR = os.path.join(HERE, "reports")
TEACHER_PATH = os.path.join(MODELS_DIR, "best_densenet_aug.h5")
STUDENT_PATH = os.path.join(MODELS_DIR, "best_cnn_v2_distilled.h5")
TARGETS_NPZ = os.path.join(REPORTS_DIR, "teacher_targets.npz")
HISTORY_JSON = os.path.join(REPORTS_DIR, "distill_history.json")

IMG_SIZE, BATCH, SEED = 64, 32, 42
ALPHA = 0.3          # weight on hard labels; 0.7 on the teacher's soft targets
TEMPERATURE = 3.0
EPOCHS = 45

np.random.seed(SEED)
tf.random.set_seed(SEED)

TTA = {"identity": lambda a: a, "hflip": lambda a: a[:, ::-1],
       "vflip": lambda a: a[::-1], "hvflip": lambda a: a[::-1, ::-1]}

splits = build_splits()
df_train, y_train = as_dataframe(splits["train"]), np.array(splits["train"]["labels"])
df_val, y_val = as_dataframe(splits["inner_val"]), np.array(splits["inner_val"]["labels"])

print(f"[info] TF {tf.__version__} | cores {NUM_CORES}", flush=True)
print(f"[info] alpha={ALPHA} (hard) | temperature={TEMPERATURE}", flush=True)

# ---- Teacher soft targets (computed once, cached) ----
if os.path.exists(TARGETS_NPZ):
    z = np.load(TARGETS_NPZ)
    t_train, t_val = z["train"], z["val"]
    print("[info] reusing cached teacher targets", flush=True)
else:
    print("[info] scoring training set with teacher (4-view TTA, ~17 min)", flush=True)
    teacher = tf.keras.models.load_model(TEACHER_PATH, compile=False)

    def teacher_probs(df):
        views = []
        for fn in TTA.values():
            gen = ImageDataGenerator(
                preprocessing_function=lambda a, f=fn: densenet_preprocess(f(a))
            ).flow_from_dataframe(
                df, directory=None, x_col="filename", y_col="class", classes=CLASS_NAMES,
                class_mode="binary", target_size=(96, 96), batch_size=64,
                shuffle=False, validate_filenames=False)
            views.append(teacher.predict(gen, verbose=0).flatten())
        return np.stack(views).mean(axis=0)

    t0 = time.time()
    t_train = teacher_probs(df_train)
    t_val = teacher_probs(df_val)
    np.savez(TARGETS_NPZ, train=t_train, val=t_val)
    print(f"[info] teacher scoring took {(time.time()-t0)/60:.1f} min", flush=True)
    tf.keras.backend.clear_session()

teacher_acc = float(((t_train >= 0.5).astype(int) == y_train).mean())
print(f"[info] teacher train accuracy: {teacher_acc:.4f}  "
      f"(mean prob {t_train.mean():.4f})", flush=True)

# ---- Data: y carries [hard_label, teacher_prob] so the loss can use both ----
df_train = df_train.assign(label=y_train.astype("float32"), teacher=t_train.astype("float32"))
df_val = df_val.assign(label=y_val.astype("float32"), teacher=t_val.astype("float32"))

AUG = dict(rotation_range=40, width_shift_range=0.10, height_shift_range=0.10,
           zoom_range=0.15, horizontal_flip=True, vertical_flip=True,
           fill_mode="constant", cval=0)


def flow(datagen, df, shuffle):
    return datagen.flow_from_dataframe(
        df, directory=None, x_col="filename", y_col=["label", "teacher"],
        class_mode="raw", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
        shuffle=shuffle, seed=SEED, validate_filenames=False)


train_gen = flow(ImageDataGenerator(rescale=1.0 / 255, **AUG), df_train, True)
val_gen = flow(ImageDataGenerator(rescale=1.0 / 255), df_val, False)
print(f"[info] train {train_gen.samples} | inner_val {val_gen.samples} | "
      f"steps/epoch {len(train_gen)}", flush=True)

EPS = 1e-7


def _logit(p):
    p = tf.clip_by_value(p, EPS, 1.0 - EPS)
    return tf.math.log(p / (1.0 - p))


def distill_loss(y_true, y_pred):
    hard = y_true[:, 0:1]
    p_t = y_true[:, 1:2]
    p_s = tf.clip_by_value(y_pred, EPS, 1.0 - EPS)

    hard_loss = tf.keras.losses.binary_crossentropy(hard, p_s)
    soft_t = tf.sigmoid(_logit(p_t) / TEMPERATURE)
    soft_s = tf.sigmoid(_logit(p_s) / TEMPERATURE)
    soft_loss = tf.keras.losses.binary_crossentropy(soft_t, soft_s)
    # T^2 keeps the soft-target gradients on the same scale as the hard-label ones
    # (Hinton et al. 2015), otherwise softening shrinks them by ~1/T^2.
    return ALPHA * hard_loss + (1.0 - ALPHA) * (TEMPERATURE ** 2) * soft_loss


def hard_bce(y_true, y_pred):
    """Plain BCE vs true labels -- comparable to val_loss in the non-distilled runs."""
    return tf.keras.losses.binary_crossentropy(y_true[:, 0:1], y_pred)


def hard_acc(y_true, y_pred):
    return tf.keras.metrics.binary_accuracy(y_true[:, 0:1], y_pred)


student = build_custom_cnn_v2((IMG_SIZE, IMG_SIZE, 3))
student.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=distill_loss,
                metrics=[hard_acc, hard_bce])

print(f"\n=== Distilling into CNN v2 ({student.count_params():,} params, "
      f"up to {EPOCHS} epochs, patience 8 on val_hard_bce) ===", flush=True)

t0 = time.time()
hist = student.fit(
    train_gen, validation_data=val_gen, epochs=EPOCHS, verbose=2,
    callbacks=[
        # mode="min" is required: Keras infers direction from the metric NAME, and a
        # custom `hard_bce` is not one it recognises as lower-is-better.
        EarlyStopping(monitor="val_hard_bce", mode="min", patience=8,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(STUDENT_PATH, monitor="val_hard_bce", mode="min",
                        save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_hard_bce", mode="min", factor=0.5, patience=3,
                          min_lr=1e-6, verbose=1),
        CSVLogger(os.path.join(REPORTS_DIR, "distill_history.csv")),
    ])
elapsed = time.time() - t0

h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
best = int(np.argmin(h["val_hard_bce"]))
run = {"model": "cnn_v2_distilled", "teacher": "densenet_aug", "alpha": ALPHA,
       "temperature": TEMPERATURE, "img_size": IMG_SIZE,
       "total_params": int(student.count_params()), "history": h,
       "epochs_ran": len(h["loss"]), "best_epoch": best + 1,
       "best_val_hard_bce": float(h["val_hard_bce"][best]),
       "best_val_hard_acc": float(h["val_hard_acc"][best]),
       "elapsed_seconds": elapsed}

student.save(STUDENT_PATH)
with open(HISTORY_JSON, "w") as f:
    json.dump(run, f, indent=2)

print(f"\n[done] best epoch        : {run['best_epoch']}", flush=True)
print(f"[done] best val_hard_bce : {run['best_val_hard_bce']:.4f}", flush=True)
print(f"[done] best val_hard_acc : {run['best_val_hard_acc']:.4f}", flush=True)
print(f"[done] elapsed           : {elapsed/60:.1f} min", flush=True)
print(f"[done] model -> {STUDENT_PATH}", flush=True)
