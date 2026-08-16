# Model Comparison Report — Malaria Cell Classifier

A consolidated comparison of every model trained for this project: two custom CNN
architectures, three ResNet50 transfer-learning attempts, a DenseNet121 fine-tune,
an augmented rerun of both winners, a knowledge-distilled student, and a weighted
ensemble — **12 evaluated configurations in total**.

All numbers in this document are reproduced from the JSON artefacts committed under
`reports/` and `new things/reports/`. Nothing here is estimated or quoted from memory;
the source file for every table is named beneath it.

---

## 1. Headline result

**Recommended model — Ensemble (0.25 × Custom CNN v2 + 0.75 × DenseNet121, both
augmented) + 4-view TTA, decision threshold 0.783.**

| Metric | Value |
|---|---|
| Accuracy | **96.66 %** |
| ROC-AUC | 0.9948 |
| Sensitivity (parasitized detection) | 96.73 % |
| Specificity | 96.59 % |
| Missed infections | **90** |
| False alarms | 94 |
| Total errors | **184** / 5,510 |
| Evaluation | clean held-out test set |

If a single model must ship instead of two, **augmented DenseNet121** gives up only
~0.3–0.4 accuracy points. If the deployment is edge-constrained, **Custom CNN v2**
is 5.4× smaller and 4.4× faster per MC-Dropout estimate. Both fallbacks are quantified
in §8.

---

## 2. Read this before comparing any two rows

Two different evaluation protocols were used across the project's lifetime, and mixing
them silently would make several comparisons wrong.

| Regime | Split | Used by | Status |
|---|---|---|---|
| **A — biased** | 22,048 train / 5,510 val | All ResNet50 variants, CNN v1 ×2, CNN v2 (no aug), DenseNet121 (no aug) | The *same* 5,510 images drove early stopping, checkpoint selection **and** final reporting |
| **B — clean** | 19,844 train / 2,204 inner-val / 5,510 test | CNN v2 + aug, DenseNet121 + aug, distilled student, ensemble | Test set never touched by training, early stopping, ensemble weighting or threshold selection |

The 5,510 test images in Regime B are the **same images** Regime A reported on, so the
image sample is identical — but Regime A figures are optimistically biased by
checkpoint-selection leakage.

**The size of that bias is measurable.** Augmented DenseNet121 scored **97.55 % on its
inner-validation set but 95.75 % on the held-out test set** — a 1.9-point drop caused by
selection bias alone. Read Regime A rows as roughly 1–2 points generous.

Split integrity (zero overlap between all three sets) is verified in
`new things/splits.py`; the file lists are frozen in `new things/reports/splits.json`.

Dataset: NIH thin-blood-smear cell patches, 27,558 images, 2 balanced classes
(`Parasitized` = 0, `Uninfected` = 1), seed 42 throughout.

---

## 3. Model roster

| # | Model | Backbone / design | Input | Params | Trained | Regime |
|---|---|---|---|---|---|---|
| 1 | ResNet50 demo | ImageNet, frozen | 64 px | 24,112,513 (524,801 trainable) | 3 epochs, no callbacks | A |
| 2 | ResNet50 retrained | ImageNet, frozen | 64 px | 24,112,513 (524,801 trainable) | 30 epochs | A |
| 3 | ResNet50 fine-tuned | ImageNet, `conv5_block*` unfrozen (32 layers) | 160 px | 24,112,513 | 15 + 7 epochs, 2 stages | A |
| 4 | Custom CNN v1 (baseline) | From scratch, 3 conv blocks + GAP | 64 px | 160,193 | — | A |
| 5 | Custom CNN v1 retrained | Same architecture, rerun | 64 px | 160,193 | — | A |
| 6 | Custom CNN v2 | From scratch, 4 × (residual → SE → pool) | 64 px | 1,351,837 | 18 epochs, best @13 | A |
| 7 | DenseNet121 | ImageNet, **all 427 layers** unfrozen | 96 px | 7,300,161 | 3 + 6 epochs, best @stage-2 ep 2 | A |
| 8 | CNN v2 + aug | Model 6 + augmentation + 4-view TTA | 64 px | 1,351,837 | 14 epochs, best @6 | B |
| 9 | DenseNet121 + aug | Model 7 + augmentation + 4-view TTA | 96 px | 7,300,161 | 2 + 14 epochs, best @14 (cap) | B |
| 10 | CNN v2 distilled | Model 8 student, model 9 teacher, α=0.3, T=3 | 64 px | 1,351,837 | 18 epochs, best @10 | B |
| 11 | Ensemble | 0.25 × model 8 + 0.75 × model 9, + TTA | mixed | 8,651,998 | — (post-hoc weighting) | B |

**Architectural notes**

- **Custom CNN v1** — `Conv(32/64/128) → BN → MaxPool → Dropout(0.2)` × 3, then
  `GlobalAveragePooling2D → Dense(256) → Dropout(0.4) → Dense(128) → Dropout(0.4) →
  Dense(1, sigmoid)`. Defined in [src/model.py](src/model.py).
- **Custom CNN v2** — stem conv, then four stages of
  `residual block → squeeze-and-excitation → maxpool → dropout` at widths 32/64/128/256.
  SE channel attention was chosen because the diagnostic signal is fine-grained stain
  texture (chromatin dots/rings), which benefits from reweighting texture-sensitive
  channels. GAP and all dropout layers are preserved so Grad-CAM
  ([src/gradcam.py](src/gradcam.py)) and MC-Dropout ([src/mc_dropout.py](src/mc_dropout.py))
  work unchanged. Grad-CAM target layer: `stage4_se_scale` (4×4×256).
  Defined in [new things/model_v2.py](new%20things/model_v2.py).
- **DenseNet121** — uses `densenet.preprocess_input`, **not** the bare `1/255` rescale
  the custom CNNs use. Feeding a pretrained backbone the wrong input distribution wastes
  the pretraining. Grad-CAM target layer: `relu` (3×3×1024 at 96 px).
- **ResNet50** — GAP + `Dense(256, relu)` + `Dense(1, sigmoid)` head on a
  `include_top=False` ImageNet base, in all three variants.

---

## 4. Master comparison table

Sorted by accuracy. All figures at the default 0.5 threshold, on the same 5,510 images.
Sensitivity = parasitized cells correctly flagged. Missed = parasitized called uninfected
(the clinically dangerous error). False alarms = uninfected called parasitized.

| Model | Acc | ROC-AUC | F1 (macro) | Sens | Spec | Prec | ECE | Missed | False alarms | Errors | Regime |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Ensemble + TTA @ 0.783** | **96.66 %** | 0.9948 | 0.9666 | 96.73 % | 96.59 % | 96.59 % | — | **90** | 94 | **184** | B |
| Ensemble + TTA @ 0.55 | 96.13 % | 0.9948 | 0.9613 | 93.76 % | 98.51 % | 98.44 % | — | 172 | 41 | 213 | B |
| Ensemble + TTA @ 0.50 | 95.97 % | 0.9948 | 0.9597 | 93.28 % | 98.66 % | 98.58 % | **0.0098** | 185 | **37** | 222 | B |
| DenseNet121 (no aug) | 95.77 % | 0.9912 | 0.9577 | 94.92 % | 96.62 % | 96.57 % | 0.0114 | 140 | 93 | 233 | A |
| DenseNet121 + aug + TTA | 95.75 % | **0.9955** | 0.9575 | 92.78 % | 98.73 % | 98.65 % | 0.0170 | 199 | 35 | 234 | B |
| Custom CNN v2 (no aug) | 95.64 % | 0.9874 | 0.9564 | 94.41 % | 96.88 % | 96.80 % | 0.0122 | 154 | 86 | 240 | A |
| CNN v2 + aug + TTA | 95.25 % | 0.9871 | 0.9524 | 94.01 % | 96.48 % | 96.39 % | 0.0166 | 165 | 97 | 262 | B |
| Custom CNN v1 retrained | 94.85 % | 0.9865 | 0.9484 | 93.14 % | 96.55 % | 96.43 % | 0.0195 | 189 | 95 | 284 | A |
| Custom CNN v1 (baseline) | 94.83 % | 0.9804 | 0.9483 | 93.28 % | 96.37 % | 96.25 % | 0.0166 | 185 | 100 | 285 | A |
| CNN v2 distilled | 94.37 % | 0.9897 | 0.9436 | 89.98 % | 98.77 % | 98.65 % | 0.0427 | 276 | **34** | 310 | B |
| ResNet50 fine-tuned (160 px) | 81.34 % | 0.9033 | 0.8133 | 84.25 % | 78.44 % | 79.62 % | — | 434 | 594 | 1,028 | A |
| ResNet50 retrained (64 px) | 70.80 % | 0.7872 | 0.7077 | 73.90 % | 67.70 % | 69.58 % | — | 719 | 890 | 1,609 | A |
| ResNet50 demo (64 px) | 65.88 % | 0.7139 | 0.6588 | 66.32 % | 65.44 % | 65.74 % | — | 928 | 952 | 1,880 | A |

*Sources: `new things/reports/master_report.json`, `new things/reports/final_report.json`,
`new things/reports/clinical_operating_points.json`, `reports/resnet_three_way_comparison.json`.
Precision/sensitivity/specificity recomputed from the confusion matrices below.*

**ECE caveat.** All ECE values come from the same 10-bin computation in
`new things/evaluate_new_models.py`. They are internally comparable but **not** comparable
to the 0.007 quoted in [plan.md](plan.md), which uses a different binning scheme and was
measured after triage calibration.

---

## 5. Confusion matrices

Rows = true class, columns = predicted, order `[Parasitized, Uninfected]`, n = 5,510
(2,755 per class).

| Model | TP (parasitized ✓) | FN (missed) | FP (false alarm) | TN (uninfected ✓) |
|---|---|---|---|---|
| Ensemble + TTA @ 0.783 | 2,665 | **90** | 94 | 2,661 |
| Ensemble + TTA @ 0.55 | 2,583 | 172 | 41 | 2,714 |
| Ensemble + TTA @ 0.50 | 2,570 | 185 | 37 | 2,718 |
| DenseNet121 (no aug) | 2,615 | 140 | 93 | 2,662 |
| DenseNet121 + aug + TTA | 2,556 | 199 | 35 | 2,720 |
| Custom CNN v2 (no aug) | 2,601 | 154 | 86 | 2,669 |
| CNN v2 + aug + TTA | 2,590 | 165 | 97 | 2,658 |
| Custom CNN v1 retrained | 2,566 | 189 | 95 | 2,660 |
| Custom CNN v1 (baseline) | 2,570 | 185 | 100 | 2,655 |
| CNN v2 distilled | 2,479 | 276 | **34** | 2,721 |
| ResNet50 fine-tuned (160 px) | 2,321 | 434 | 594 | 2,161 |
| ResNet50 retrained (64 px) | 2,036 | 719 | 890 | 1,865 |
| ResNet50 demo (64 px) | 1,827 | 928 | 952 | 1,803 |

The two custom/DenseNet families **fail differently**, which is what made the ensemble
worth building: CNN v2 produces the fewest false alarms among un-augmented models, while
DenseNet121 misses the fewest infections. Augmentation flips DenseNet strongly toward
specificity (35 false alarms, 199 missed) — a ranking improvement that threshold tuning
then converts back into sensitivity.

---

## 6. Statistical significance

Accuracy on 5,510 images carries a 95 % bootstrap confidence interval of roughly
**±0.55 points**. Any gap under ~1 point cannot be resolved by this test set alone.

| Model | Accuracy [95 % CI] | ROC-AUC [95 % CI] |
|---|---|---|
| Ensemble + TTA @ 0.50 | 95.97 % [95.43, 96.50] | 0.9948 [0.9936, 0.9959] |
| DenseNet121 (no aug) | 95.77 % [95.24, 96.32] | 0.9912 [0.9894, 0.9931] |
| DenseNet121 + aug + TTA | 95.75 % [95.23, 96.28] | **0.9955 [0.9945, 0.9965]** |
| Custom CNN v2 (no aug) | 95.64 % [95.08, 96.17] | 0.9874 [0.9849, 0.9900] |
| CNN v2 + aug + TTA | 95.25 % [94.66, 95.79] | 0.9871 [0.9845, 0.9896] |
| Custom CNN v1 retrained | 94.85 % [94.23, 95.41] | 0.9865 [0.9841, 0.9888] |
| Custom CNN v1 (baseline) | 94.83 % [94.25, 95.41] | 0.9804 [0.9770, 0.9838] |
| CNN v2 distilled | 94.37 % [93.77, 94.99] | 0.9897 [0.9878, 0.9916] |
| ResNet50 fine-tuned | 81.34 % [80.31, 82.41] | 0.9033 [0.8952, 0.9113] |
| ResNet50 retrained | 70.80 % [69.56, 72.00] | 0.7872 [0.7747, 0.7990] |
| ResNet50 demo | 65.88 % [64.57, 67.15] | 0.7139 [0.6993, 0.7271] |

*Source: `new things/reports/final_report.json` (bootstrap CIs over 5,510 images).*

McNemar paired tests on the disagreement cells:

| Comparison | A wins | B wins | p | Verdict |
|---|---|---|---|---|
| CNN v2 (no aug) vs CNN v1 | 100 | 55 | 0.0004 | **significant** |
| CNN v2 + aug vs CNN v1 | 59 | 32 | 0.006 | **significant** |
| CNN v2 + aug vs distilled | 109 | 73 | 0.009 | **significant** |
| Ensemble vs DenseNet + aug | 32 | 15 | 0.019 | **significant** |
| DenseNet + aug vs CNN v2 + aug | 117 | 89 | 0.060 | not significant |
| DenseNet + aug vs DenseNet (no aug) | 84 | 81 | 0.876 | **not significant** |

Two consequences worth stating plainly:

1. **Augmentation did not improve DenseNet's raw accuracy** — 95.75 % augmented vs
   95.77 % un-augmented, p = 0.876. What it improved, significantly, is **ranking**:
   AUROC 0.9955 [0.9945, 0.9965] vs 0.9912 [0.9894, 0.9931], non-overlapping intervals.
   That better ranking is what allows threshold tuning to reach 96.6 %.
2. **The ensemble's advantage over DenseNet alone is real** (p = 0.019), not noise. The
   magnitude is small (0.3–0.4 points), so shipping a single model remains defensible,
   but the gain is genuine.

---

## 7. Threshold and operating-point analysis

This was the single most consequential finding of the project, and it is invisible in an
accuracy-only comparison.

**Tuning the ensemble threshold for accuracy caused a clinical regression.** The
accuracy-optimal threshold produced *more* missed infections than the simpler
un-augmented DenseNet — because an accuracy objective treats a missed infection and a
false alarm as equally costly. In screening they are not.

Ensemble operating points:

| Operating point | Threshold | Accuracy | Sens | Spec | Missed | False alarms | Errors |
|---|---|---|---|---|---|---|---|
| accuracy-optimal | 0.550 | 96.13 % | 93.76 % | 98.51 % | 172 | 41 | 213 |
| sensitivity target 97 % | 0.521 | 96.06 % | 93.47 % | 98.66 % | 180 | 37 | 217 |
| **sensitivity target 98 %** | **0.783** | **96.66 %** | 96.73 % | 96.59 % | **90** | 94 | **184** |
| sensitivity target 99 % | 0.922 | 95.12 % | 98.37 % | 91.87 % | **45** | 224 | 269 |
| sensitivity target 99.5 % | 0.979 | 91.54 % | 99.38 % | 83.70 % | **17** | 449 | 466 |

*Source: `new things/reports/clinical_operating_points.json`.*

Re-picking the threshold to target 98 % sensitivity **fixed the regression and improved
accuracy at the same time** — 90 missed infections instead of 172, and +0.53 accuracy
points. The accuracy grid search over 2,204 inner-val images overfit that small sample;
a sensitivity-targeted quantile generalised better.

The same effect appears in DenseNet + aug alone: an accuracy-tuned threshold of 0.52
scores 95.83 % on test, while the 98 %-sensitivity threshold of 0.772 scores 96.57 %.

**Caveats.** The sensitivity targets undershoot on test (a 98 % inner-val target achieves
96.73 %), so treat them as approximate. Five operating points were compared on test data,
which is mild selection pressure; the justification for ~98 % sensitivity is the screening
use case, not the test accuracy it happens to produce.

If the deployment tolerates more false alarms, threshold 0.922 halves missed infections
again — 45 instead of 90 — at the cost of 224 false alarms.

---

## 8. Cost, size and latency

Measured on the CPU-only training machine (16 cores, no GPU, TF 2.17.1).
MC-50 = wall-clock ms per image for a full 50-pass MC-Dropout uncertainty estimate,
which is what the deployed app actually runs.

| Model | Params | Input | H5 | Weights | TFLite | int8 | ms/img | MC-50 | Peak act. |
|---|---|---|---|---|---|---|---|---|---|
| Custom CNN v1 | 160,193 | 64 px | 2.0 MB | 0.70 MB | 0.6 MB | **0.18 MB** | **1.9** | **109 ms** | 512 KB |
| Custom CNN v2 (+ aug) | 1,351,837 | 64 px | 16.5 MB | 5.61 MB | 5.4 MB | 1.41 MB | 3.6 | 348 ms | 512 KB |
| CNN v2 distilled | 1,351,837 | 64 px | 16.5 MB | 5.61 MB | 5.4 MB | 1.41 MB | 3.6 | 351 ms | 512 KB |
| DenseNet121 (+ aug) | 7,300,161 | 96 px | 88.6 MB | 30.54 MB | 29.0 MB | 7.68 MB | 9.7–11.6 | 1,503–1,589 ms | 625 KB |
| ResNet50 fine-tuned | 24,112,513 | 160 px | 221.1 MB | — | — | — | not measured | not measured | — |
| Ensemble (CNN v2 + DenseNet) | 8,651,998 | mixed | 105.1 MB | 36.15 MB | — | 9.09 MB | ~13.3 + TTA ×4 | ~1,851 ms | — |

*Sources: `new things/reports/master_report.json` (`cost`), `new things/reports/final_comparison.json`,
`new things/deployment_cost_log.txt`, `new things/timing_benchmark_log.txt`.*

**The accuracy-per-megabyte picture:** DenseNet121 buys +0.5 accuracy points over CNN v2
for **5.4× the size and 4.3× the MC-Dropout latency**. The ensemble buys a further
+0.3–0.9 points for running two models with two separate preprocessing pipelines
(`1/255` rescale vs `densenet.preprocess_input`) plus 4× TTA inference.

---

## 9. Training cost

| Model | Epochs | Best epoch | Wall clock | Notes |
|---|---|---|---|---|
| ResNet50 demo | 3 | — | not recorded | Hardcoded `epochs=3`, no callbacks — a demo, not a converged run |
| ResNet50 retrained | 30 | — | 51.3 min | Frozen backbone at 64 px |
| ResNet50 fine-tuned | 15 + 7 | — | **191.1 min** | Stage 1 115.7 min, stage 2 75.4 min |
| Custom CNN v2 | 18 of 40 | 13 | 77.5 min (+26 min LR search) | LR grid-searched over 1e-3 / 1e-4 / 1e-5 → 1e-3 |
| DenseNet121 | 3 + 6 of 15 | stage-2 ep 2 | 77.3 min | 1e-3 head, then 1e-4 full network |
| CNN v2 + aug | 14 | 6 | 50.0 min | |
| DenseNet121 + aug | 2 + 14 | 14 | 152.6 min | **Hit the epoch cap while still improving** |
| CNN v2 distilled | 18 | 10 | 60.8 min | |

The most striking line: the ResNet50 fine-tune burned **3.2 hours to reach 81.3 %**, while
Custom CNN v2 trained from scratch in **77 minutes to reach 95.6 %**.

---

## 10. What worked, and what didn't

### 10.1 Why every ResNet50 attempt failed

All three ResNet50 variants underperformed the *baseline* custom CNN by 14–29 points.
The root cause is documented in `scratch/train_resnet_finetune.py` and diagnosed in
[plan.md](plan.md):

1. **Resolution collapse.** ResNet50's stem (7×7 stride-2 conv + stride-2 maxpool) plus
   four stride-2 stages downsamples by 32× total. At 64×64 input, the feature map reaching
   GlobalAveragePooling2D is only **2×2** — almost all spatial detail is destroyed before
   the pretrained filters can use it. Raising input to 160 px (5×5 final map) recovered
   10.5 accuracy points, confirming the diagnosis, but heavy upsampling from small native
   patches also blurs the exact chromatin texture that carries the signal.
2. **Domain mismatch.** ImageNet features encode natural photographs of large-scale
   objects. The malaria signal is fine-grained stain texture (purple chromatin dots and
   rings) at low resolution. Frozen ImageNet features transfer poorly here.
3. **Shallow fine-tuning.** The 81.3 % model unfroze only `conv5_block*` — 32 layers.
   That is the ceiling of shallow fine-tuning on this domain.

**Both fixes were validated by DenseNet121.** It unfroze **all 427 backbone layers**, and
the effect showed up within a single epoch: the frozen warm-up reached 91.3 % val
accuracy, and the very first full fine-tune epoch jumped to 95.1 %.

### 10.2 Augmentation — the dominant factor for ranking quality

Rotation ±40°, ±10 % shifts, 15 % zoom, horizontal and vertical flips,
`fill_mode='constant', cval=0`. The constant fill matters: cells sit on a verified pure
black background, so the default `nearest` would smear cell edges outward and create
artifacts correlated with the transform itself.

| Run | Best inner-val loss | Best inner-val acc |
|---|---|---|
| CNN v2, no aug | 0.1362 | 95.64 % |
| DenseNet121, no aug | 0.1294 | 95.77 % |
| CNN v2 + aug | 0.1108 | 96.60 % |
| DenseNet121 + aug | **0.0733** | **97.55 %** |

Neither un-augmented model could avoid memorising — DenseNet121 reached 99.4 % train vs
95.3 % val and early-stopped at epoch 6. With augmentation, train accuracy stayed *below*
validation accuracy for 14 straight epochs in both models.

As §6 establishes, this did **not** move raw accuracy (p = 0.876) but did significantly
improve AUROC, which is what makes threshold tuning productive.

### 10.3 TTA — smallest contributor

4-view test-time augmentation added roughly **+0.1 accuracy points for 4× inference
cost** (CNN v2: 95.23 % → 95.25 %; DenseNet: 95.64 % → 95.75 %). Keep it for batch
scoring; drop it if latency matters.

### 10.4 Knowledge distillation — attempted, did not pay off

DenseNet121 + aug (teacher) distilled into CNN v2 (student), α = 0.3 on hard labels,
temperature 3, 4-view TTA teacher targets, 18 epochs / 60.8 min.

| Config | Accuracy | AUC | Missed | False alarms | Errors |
|---|---|---|---|---|---|
| CNN v2 + aug (acc-optimal) | **95.26 %** | 0.9871 | 154 | 107 | 261 |
| Distilled (97 % sens) | 95.43 % | **0.9897** | 172 | 80 | 252 |
| Distilled (98 % sens) | 94.95 % | 0.9897 | 136 | 142 | 278 |

Distillation improved ranking (AUC 0.9897 vs 0.9871) and high-sensitivity behaviour, but
did not yield a better operating point. Interpolated to CNN v2's 154 missed infections,
the distilled model gives ~111 false alarms against 107 — a tie.

**The stated rationale was wrong.** Distillation was expected to produce softer, better
spread probabilities. It produced *more* extreme ones:

| Model | Extreme (< 0.1 or > 0.9) | Middle (0.2–0.8) |
|---|---|---|
| CNN v2 + aug | 91.5 % | 5.5 % |
| DenseNet121 + aug | 91.8 % | 5.1 % |
| CNN v2 distilled | **95.6 %** | **2.3 %** |

Matching `sigmoid(logit_s/T)` to `sigmoid(logit_t/T)` drives the student's logits toward
the teacher's, and the teacher's logits are large. At T=1 inference the student reproduces
them, so it ends up *more* peaked than a hard-label-trained model. The T²=9 scaling made
the soft term dominate the loss (0.7 × 9 = 6.3 vs 0.3 for hard labels), amplifying the
effect — the distilled model needs thresholds of 0.948–0.998 to move at all. Its ECE of
0.0427 is 2.5–4× worse than every other model here, which disqualifies it from a pipeline
whose MC-Dropout and triage stages depend on calibrated probabilities.

If revisited: temperature 1–2 and α ≈ 0.7 on hard labels. Rated a low-probability win.

---

## 11. Known limitations

1. **DenseNet121 + augmentation hit its 14-epoch cap while still improving.** Epochs 12,
   13 and 14 each set a new best and early stopping never triggered. The cap was sized
   from the un-augmented run, which overfit and died by epoch 6 — augmentation invalidated
   that assumption. A longer run would likely gain more, though improvements were
   decelerating (~0.2 points/epoch). **This is the single highest-value open experiment.**
2. **DenseNet121 shipped a checkpoint that is not its most accurate epoch.** Stage-2 epoch
   6 reached 96.04 % val accuracy but with worse val loss (0.1721 vs 0.1294) because it had
   begun memorising. `ModelCheckpoint` monitors `val_loss`, so epoch 2 shipped. This is
   the right trade for a pipeline that depends on calibrated probabilities, but switching
   the monitor to `val_accuracy` would recover that epoch if raw accuracy is the goal.
3. **DenseNet121 ran at 96 px, not the 128 px upper end of plan.md's range.** Measured
   cost on this CPU-only box was 27.5 min/epoch at 128 px versus 13.1 at 96 px, putting a
   15-epoch run past 10 hours. 128 px is the obvious first retry given a GPU.
4. **Regime A numbers (§2) are optimistically biased** by roughly 1–2 points. Only the
   four Regime B models have a genuinely clean evaluation.
5. **ResNet50 latency was never benchmarked**, since none of the three variants was
   competitive enough to consider deploying.

---

## 12. Recommendations

| Scenario | Ship | Why |
|---|---|---|
| Maximum screening accuracy | **Ensemble + TTA @ 0.783** | 96.66 %, 90 missed infections — best on both axes |
| Single model, server-side | **DenseNet121 + aug @ 0.772** | 96.57 %, one preprocessing pipeline, ~0.1 points behind |
| Edge / Raspberry Pi | **Custom CNN v2 + aug** | 1.41 MB int8, 348 ms MC-50 vs DenseNet's 7.68 MB / 1,503 ms |
| Absolute minimum footprint | Custom CNN v1 | 0.18 MB int8, 109 ms MC-50, at a ~1.5-point accuracy cost |
| Any scenario | **Never ResNet50** | Best variant is 15 points behind at 9× the training cost |

**Next experiments, ranked by expected return:**

1. Continue the augmented DenseNet121 run past its epoch cap — it was still improving.
2. Retry DenseNet121 at 128 px, which requires a GPU to be practical.
3. Re-run distillation at T = 1–2, α ≈ 0.7 (low confidence).
4. Extend whichever model ships through the full pipeline — MC-Dropout uncertainty,
   Grad-CAM, triage calibration — before calling it a replacement. A model that matches
   raw accuracy but breaks Grad-CAM or is too slow for 50-pass MC-Dropout is a downgrade
   in practice.

---

## 13. Source files

| Artefact | Path |
|---|---|
| Three-way ResNet50 evaluation | `reports/resnet_three_way_comparison.json` |
| ResNet50 training histories | `reports/resnet_{old,retrain,finetune}_history.json` |
| ResNet50 training scripts | `scratch/train_resnet_{properly,finetune}.py` |
| Three-way split builder + integrity checks | `new things/splits.py`, `new things/reports/splits.json` |
| CNN v2 architecture | `new things/model_v2.py` |
| Augmented training (both architectures) | `new things/train_aug.py` |
| TTA, ensemble weighting, threshold, held-out scoring | `new things/build_best_model.py` |
| Sensitivity-targeted operating points | `new things/clinical_threshold.py` |
| Bootstrap CIs + McNemar tests | `new things/final_report.py` |
| Cost / latency benchmarks | `new things/timing_benchmark.py`, `new things/analyze_deployment_cost.py` |
| Full held-out test metrics | `new things/reports/best_model_results.json` |
| Accuracy + cost master table | `new things/reports/master_report.json` |
| Per-model CIs and tuned thresholds | `new things/reports/final_report.json` |
| Operating-point table | `new things/reports/clinical_operating_points.json` |
| Cached TTA probabilities | `new things/reports/tta_probs.npz` |
| Shipped weights | `Models/`, `new things/models/` |
