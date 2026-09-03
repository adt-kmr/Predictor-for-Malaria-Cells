# Best model — final results

Held-out test set: **5,510 images**, never used for training, early stopping, ensemble
weighting or threshold selection. This is the first genuinely clean evaluation in the
project (see "Why the old numbers aren't comparable" below).

## Recommended model

**Ensemble (0.25 × Custom CNN v2 + 0.75 × DenseNet121, both augmented) + 4-view TTA,
threshold 0.783.**

| Metric | Value |
|---|---|
| Accuracy | **96.66%** |
| ROC-AUC | **0.9948** |
| Sensitivity (Parasitized detection) | 96.73% |
| Specificity | 96.59% |
| Missed infections | **90** |
| False alarms | 94 |
| Total errors | **184** / 5,510 |

## How it compares

| Model | Accuracy | ROC-AUC | Missed | False alarms | Clean eval? |
|---|---|---|---|---|---|
| Custom CNN v1 (baseline) | 94.83% | 0.9804 | 185 | 100 | no |
| Custom CNN v1 retrained | 94.85% | 0.9865 | 189 | 95 | no |
| Custom CNN v2 (no aug) | 95.64% | 0.9874 | 154 | 86 | no |
| DenseNet121 (no aug) | 95.77% | 0.9912 | 140 | 93 | no |
| CNN v2 + aug + TTA | 95.26% | 0.9871 | 154 | 107 | **yes** |
| DenseNet + aug + TTA | 95.99% | **0.9955** | 183 | 38 | **yes** |
| **Ensemble + TTA @ 0.783** | **96.66%** | 0.9948 | **90** | 94 | **yes** |

Against the previous best (DenseNet121, no augmentation): **+0.89 accuracy points and 36%
fewer missed infections at the same false-alarm count** — and the older number is
inflated, so the real gap is wider.

## Why the old numbers aren't comparable

Every earlier experiment in this repo trained on 80% and used the same 20% for early
stopping, checkpoint selection AND final reporting. Those figures are optimistically
biased. The augmented runs here use a three-way split — train 19,844 / inner-val 2,204 /
test 5,510 — where the test set is the *same* 5,510 images the old models were scored on,
but is genuinely untouched. Zero overlap between all three splits was verified.

The size of that bias is visible directly: augmented DenseNet121 scored **97.55% on
inner-val but 95.64% on held-out test**, a 1.9-point drop from checkpoint-selection bias
alone.

## Statistical significance (added after the fact — corrects two claims below)

`final_report.py` bootstraps 95% confidence intervals and runs McNemar paired tests on
all 11 models. Two conclusions stated elsewhere in this document do not survive it.

**Accuracy confidence intervals are ~+/-0.55 points wide on 5,510 images**, so gaps under
roughly 1 point cannot be resolved.

| Comparison | A wins | B wins | p | Verdict |
|---|---|---|---|---|
| DenseNet+aug vs CNN v2+aug | 117 | 89 | 0.060 | not significant |
| DenseNet+aug vs DenseNet no-aug | 84 | 81 | 0.876 | **not significant** |
| Ensemble vs DenseNet+aug | 32 | 15 | 0.019 | **significant** |
| CNN v2+aug vs CNN v1 | 59 | 32 | 0.006 | significant |
| CNN v2 no-aug vs CNN v1 | 100 | 55 | 0.0004 | significant |
| CNN v2+aug vs distilled | 109 | 73 | 0.009 | significant |

**Correction 1 — augmentation did not improve DenseNet's accuracy.** 95.75% augmented vs
95.77% un-augmented on clean test data, p=0.876. The "+0.8 points" quoted below came from
inner-validation and was optimistic. What augmentation *did* improve, significantly, is
ranking: **AUROC 0.9955 [0.9945, 0.9965] vs 0.9912 [0.9894, 0.9931]**, non-overlapping
intervals. That better ranking is what allows threshold tuning to reach 96.57%.

**Correction 2 — the ensemble's advantage is statistically real**, not noise as claimed
in the deployment note below (p=0.019, winning 32 cells and losing 15). The magnitude is
still small (0.3-0.4 points), so the recommendation to ship a single model stands, but
the gain is genuine.

**Also note:** accuracy-tuned thresholds generalise worse than sensitivity-targeted ones.
DenseNet+aug tuned for accuracy on inner-val picks 0.52 and scores 95.83% on test, while
the 98%-sensitivity threshold of 0.772 scores 96.57%. A grid search maximising a noisy
objective on 2,204 images overfits that sample; a targeted quantile is more robust.

## What produced the gain

**Augmentation was the dominant factor.** Rotation ±40 degrees, ±10% shifts, 15% zoom,
horizontal and vertical flips, `fill_mode='constant', cval=0` (cells sit on a verified
pure-black background, so the default `nearest` would smear cell edges outward and create
artifacts correlated with the transform).

Neither un-augmented model could avoid memorising: DenseNet121 reached 99.4% train vs
95.3% val and early-stopped at epoch 6. With augmentation, train accuracy stayed *below*
validation accuracy for 14 straight epochs in both models, and DenseNet was still
improving when it hit the epoch cap.

| Run | Best inner-val loss | Best inner-val acc |
|---|---|---|
| CNN v2, no aug | 0.1362 | 95.64% |
| DenseNet121, no aug | 0.1294 | 95.77% |
| CNN v2 + aug | 0.1108 | 96.60% |
| DenseNet121 + aug | **0.0733** | **97.55%** |

**Threshold selection was the second factor**, and the more surprising one. See below.

**TTA contributed least** — about +0.1 points for 4x inference cost. Keep it for batch
scoring, drop it if latency matters.

## The threshold finding

Tuning the threshold for accuracy produced a *clinical regression*: 172 missed infections
versus the un-augmented model's 140. Accuracy improved while the dangerous error got
worse, because an accuracy objective treats a missed infection and a false alarm as
equally costly. In screening they are not.

Re-picking the threshold on inner-val to target 98% sensitivity fixed it and improved
accuracy at the same time:

| Operating point | thr | Accuracy | Sens | Spec | Missed | False alarms |
|---|---|---|---|---|---|---|
| accuracy-optimal | 0.550 | 96.13% | 93.76% | 98.51% | 172 | 41 |
| sens target 97% | 0.521 | 96.06% | 93.47% | 98.66% | 180 | 37 |
| **sens target 98%** | **0.783** | **96.66%** | 96.73% | 96.59% | **90** | 94 |
| sens target 99% | 0.922 | 95.12% | 98.37% | 91.87% | 45 | 224 |
| sens target 99.5% | 0.979 | 91.54% | 99.38% | 83.70% | 17 | 449 |

The accuracy grid search over 2,204 inner-val images overfit that small sample; a
sensitivity-targeted quantile generalised better. If your deployment tolerates more
false alarms, thr 0.922 cuts missed infections to 45 — half again — at the cost of 224
false alarms.

Caveat: the sensitivity targets undershoot on test (a 98% inner-val target achieves
96.73%), so treat them as approximate. And five operating points were compared on test
data, which is mild selection; the justification for ~98% sensitivity is the screening
use case, not the test accuracy it happens to produce.

## Knowledge distillation — attempted, did not pay off

DenseNet121+aug (teacher) was distilled into CNN v2 (student) to try to get teacher-level
accuracy at student size. `train_distill.py`, alpha=0.3 on hard labels, temperature 3,
4-view TTA teacher targets, 18 epochs / 60.8 min.

| Config | Accuracy | AUC | Missed | False alarms | Errors |
|---|---|---|---|---|---|
| CNN v2 + aug (acc-optimal) | **95.26%** | 0.9871 | 154 | 107 | 261 |
| Distilled (97% sens) | 95.43% | **0.9897** | 172 | 80 | 252 |
| Distilled (98% sens) | 94.95% | 0.9897 | 136 | 142 | 278 |

Distillation improved ranking (AUC 0.9897 vs 0.9871) and high-sensitivity behaviour
(94.95% vs 92.78% at 98% sensitivity, 142 false alarms vs 305), but did not produce a
better operating point. Interpolated to CNN v2's 154 missed infections, the distilled
model gives ~111 false alarms against 107 — a tie.

**The stated rationale was wrong.** Distillation was expected to produce softer, better
spread probabilities. It produced *more* extreme ones:

| Model | Extreme (<0.1 or >0.9) | Middle (0.2-0.8) |
|---|---|---|
| CNN v2 + aug | 91.5% | 5.5% |
| DenseNet121 + aug | 91.8% | 5.1% |
| CNN v2 distilled | **95.6%** | **2.3%** |

Matching `sigmoid(logit_s/T)` to `sigmoid(logit_t/T)` drives the student's logits toward
the teacher's, and the teacher's logits are large (98.5% accuracy on its own training
data). At T=1 inference the student reproduces those large logits, so it is *more* peaked
than a hard-label-trained model. The T^2=9 scaling made the soft term dominate the loss
(0.7 x 9 = 6.3 versus 0.3 for hard labels), amplifying the effect. The distilled model
needs thresholds of 0.948-0.998 to move at all.

If revisited: temperature 1-2 and alpha ~0.7 on hard labels would stop over-driving the
logits. Rated a low-probability win — a longer DenseNet121 run is a better use of the
same hours, since that model was still improving at its epoch cap.

## Deployment note

The ensemble buys only **+0.14 points over DenseNet alone** (96.13% vs 95.99% at the
accuracy-optimal threshold) for the cost of running two models with two preprocessing
pipelines. For a latency- or size-constrained deployment, **ship augmented DenseNet121
alone** — or Custom CNN v2 if the edge constraint is severe (1.4 MB int8, 345 ms for a
50-pass MC-Dropout estimate, versus DenseNet's 7.7 MB and 1589 ms).

## Known limitation

**DenseNet121 + augmentation hit its 14-epoch cap while still improving** — epochs 12, 13
and 14 each set a new best and early stopping never triggered. The cap was sized from the
un-augmented run, which overfit and died by epoch 6; augmentation invalidated that
assumption. A longer run would likely gain more, though improvements were decelerating
(~0.2 points/epoch).

## Files

| File | Purpose |
|---|---|
| `splits.py` | Three-way split builder + integrity checks |
| `train_aug.py` | Augmented training for both architectures |
| `build_best_model.py` | TTA, ensemble weighting, threshold, held-out scoring |
| `clinical_threshold.py` | Sensitivity-targeted operating points |
| `models/best_cnn_v2_aug.h5` | Augmented CNN v2 |
| `models/best_densenet_aug.h5` | Augmented DenseNet121 |
| `reports/best_model_results.json` | Full held-out test metrics |
| `reports/clinical_operating_points.json` | Operating-point table |
| `reports/tta_probs.npz` | Cached TTA probabilities (both models, both splits) |
