# Custom CNN v2 vs DenseNet121 — head-to-head

A complete side-by-side comparison of the two Tier-1 models from [`plan.md`](plan.md):
**Custom CNN v2** (residual + squeeze-and-excitation, trained from scratch at 64 px) and
**DenseNet121** (ImageNet backbone, fully fine-tuned at 96 px).

For the full 11-model roster including the v1 CNNs, the ResNet50 attempts, distillation
and the ensemble, see [`Model_Comparision.md`](Model_Comparision.md). This document covers
only these two, in more depth than that table has room for.

**One-line verdict.** DenseNet121 is the better model, but not because of accuracy — the
0.13-point accuracy gap is statistical noise (McNemar p = 0.59). It wins on **ranking
quality**: ROC-AUC 0.9912 vs 0.9874, and at any high-sensitivity operating point it needs
roughly half the false alarms for the same number of missed infections. Custom CNN v2
delivers 99.9 % of that accuracy at **5.4× smaller and 4.6× faster**, and is actually the
better choice at the high-*specificity* end of the curve.

---

## 1. Read this first — two evaluation regimes

Both models were trained twice, and the two runs are **not** comparable to each other.

| | Regime A — no augmentation | Regime B — augmentation + TTA |
|---|---|---|
| Split | 80 / 20 | train 19,844 / inner-val 2,204 / test 5,510 |
| Early stopping used | the reported 20 % split | inner-val only |
| Checkpoint selected on | the reported 20 % split | inner-val only |
| Threshold tuned on | — | inner-val only |
| Reported figures are | **optimistically biased** | **clean** |
| Artifacts | `custom_cnn_v2_model.h5`, `densenet121_model.h5` | `best_cnn_v2_aug.h5`, `best_densenet_aug.h5` |

Regime A reused the same 5,510 images for early stopping, checkpoint selection *and*
reporting, so those numbers are inflated. The size of the bias is measurable: augmented
DenseNet121 scored **97.55 % on inner-val but 95.64 % on held-out test**, a 1.9-point drop
from checkpoint-selection bias alone.

Both regimes score on the *same* 5,510 images, so a Regime A number must never be compared
against a Regime B number — but **within** a regime the two models are directly comparable.
Sections 3–9 use Regime A (both models under the identical original harness); section 10
gives the clean Regime B numbers.

---

## 2. The two models

| | Custom CNN v2 | DenseNet121 |
|---|---|---|
| Source file | `new things/model_v2.py` | `new things/train_densenet121.py` |
| Origin | from scratch, no pretraining | ImageNet weights, fully fine-tuned |
| Input | 64 × 64 (dataset-native) | 96 × 96 |
| Preprocessing | `rescale = 1/255` | `densenet.preprocess_input` |
| Backbone | stem conv, then 4 × (residual block → SE → maxpool → dropout) at widths 32/64/128/256 | DenseNet121, all 427 layers unfrozen |
| Head | GAP → 256 → 128 → sigmoid | GAP → dropout → 256 → dropout → sigmoid |
| Total params | **1,351,837** | 7,300,161 |
| Trainable params | 1,351,837 | 7,216,513 (stage 2) |
| Grad-CAM layer | `stage4_se_scale` (4×4×256) | `relu` (3×3×1024) |
| MC-Dropout ready | yes | yes |

Both keep `GlobalAveragePooling2D` and dropout so the existing XAI (`src/gradcam.py`) and
uncertainty (`src/mc_dropout.py`) pipelines work unchanged — `plan.md` rule 5.

**Why DenseNet ran at 96 px, not 224.** Measured on the CPU-only training box
(`new things/timing_benchmark_log.txt`): 96 px costs 13.1 min/epoch, 128 px costs
27.5 min/epoch, which would put a 15-epoch run past 10 hours. Cell patches are small
anyway, so heavy upsampling mostly adds interpolation blur over the chromatin texture that
carries the signal.

**Why CNN v2 has SE blocks.** The diagnostic signal is fine-grained stain texture (purple
chromatin dots and rings), so channel attention that reweights texture-sensitive channels
is cheap and targeted.

---

## 3. Headline metrics (Regime A, threshold 0.5, n = 5,510)

| Metric | Custom CNN v2 | DenseNet121 | Winner |
|---|---|---|---|
| Accuracy | 95.64 % | **95.77 %** | DenseNet (+0.13) |
| Accuracy 95 % CI | [95.08, 96.17] | [95.24, 96.32] | overlapping |
| **ROC-AUC** | 0.9874 | **0.9912** | **DenseNet** |
| ROC-AUC 95 % CI | [0.9849, 0.9900] | [0.9894, 0.9931] | non-overlapping |
| F1 (macro) | 0.9564 | **0.9577** | DenseNet |
| Precision (macro) | 0.9567 | **0.9578** | DenseNet |
| Recall (macro) | 0.9564 | **0.9577** | DenseNet |
| PR-AUC (Parasitized) | 0.9895 | **0.9919** | DenseNet |
| PR-AUC (Uninfected) | 0.9839 | **0.9906** | DenseNet |
| Brier score | 0.0355 | **0.0325** | DenseNet |
| Log loss | 0.1362 | **0.1294** | DenseNet |
| ECE (10-bin) | 0.0122 | **0.0114** | DenseNet |
| Sensitivity (Parasitized recall) | 94.41 % | **94.92 %** | DenseNet |
| Specificity (Uninfected recall) | **96.88 %** | 96.62 % | CNN v2 |
| Missed infections | 154 | **140** | DenseNet |
| False alarms | **86** | 93 | CNN v2 |
| Total errors | 240 | **233** | DenseNet |

DenseNet leads on every aggregate metric, but only the ROC-AUC gap has non-overlapping
confidence intervals. Accuracy CIs are ±0.55 points wide at this sample size, so a
0.13-point gap is unresolvable — see section 5.

**ECE caveat.** Both values come from the same 10-bin computation in
`new things/evaluate_new_models.py`. They are comparable to each other but **not** to the
0.007 quoted in `plan.md`, which uses a different binning scheme and was measured after
triage calibration.

---

## 4. Per-class breakdown

Full `classification_report` for both classes, support 2,755 each.

**Custom CNN v2**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Parasitized | **0.9680** | 0.9441 | 0.9559 | 2,755 |
| Uninfected | 0.9454 | **0.9688** | 0.9570 | 2,755 |
| macro avg | 0.9567 | 0.9564 | 0.9564 | 5,510 |

**DenseNet121**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Parasitized | 0.9657 | **0.9492** | 0.9573 | 2,755 |
| Uninfected | **0.9500** | 0.9662 | 0.9581 | 2,755 |
| macro avg | 0.9578 | 0.9577 | 0.9577 | 5,510 |

The two models trade places by class: **CNN v2 has higher precision on Parasitized**
(fewer healthy cells wrongly flagged), **DenseNet has higher recall on Parasitized**
(fewer infections missed). Since a missed infection is the clinically dangerous error,
DenseNet's trade is the better one for screening.

> **Careful with the `precision` / `recall` field names across files.** In
> `new things/reports/master_report.json` and `final_report.json`, the flat `precision`
> and `recall` keys treat **Uninfected as the positive class** (DenseNet: 0.9500 / 0.9662).
> The `Prec` column in `Model_Comparision.md` treats **Parasitized as positive**
> (DenseNet: 0.9657). Both are correct; the positive class is flipped. Only
> `new things/reports/new_models_comparison.json` carries the unambiguous per-class report
> reproduced above.

### Confusion matrices

Rows = true, columns = predicted, order `[Parasitized, Uninfected]`.

```
Custom CNN v2               DenseNet121
[2601,  154]                [2615,  140]
[  86, 2669]                [  93, 2662]
```

---

## 5. Head-to-head on the same images

Computed from the stored per-image predictions in
`new things/reports/new_models_comparison.json` (`raw_preds`, 5,510 values per model, order
verified against `true_labels`).

| | Count | Share |
|---|---|---|
| Both correct | 5,212 | 94.59 % |
| Both wrong | 175 | 3.18 % |
| CNN v2 right, DenseNet wrong | 58 | 1.05 % |
| DenseNet right, CNN v2 wrong | 65 | 1.18 % |

- **Agreement on the predicted label: 97.77 %.** Probability correlation (Pearson): 0.979.
- **McNemar exact test on the 123 discordant cells: p = 0.589 — not significant.** The
  accuracy difference between these two models cannot be distinguished from noise on this
  test set.
- Of the 175 images **both** models get wrong, 114 are missed infections and 61 are false
  alarms. These are the genuinely hard cells; no combination of these two models can fix
  them, so they are the ceiling on any ensemble built from this pair.

The practical reading: these are near-equivalent classifiers that fail on largely the same
images. Choose between them on cost and on operating-point behaviour (section 6), not on
the accuracy column.

**Averaging them anyway** (Regime A, threshold 0.5, so still optimistically biased):

| Blend | Accuracy | ROC-AUC | Missed | False alarms | Errors |
|---|---|---|---|---|---|
| CNN v2 alone | 95.64 % | 0.9874 | 154 | 86 | 240 |
| 0.25 CNN + 0.75 DenseNet | 95.97 % | 0.9912 | 144 | 78 | 222 |
| 0.50 / 0.50 | **95.99 %** | 0.9909 | 149 | **72** | **221** |
| DenseNet alone | 95.77 % | 0.9912 | **140** | 93 | 233 |

Averaging buys ~0.3 accuracy points and cuts total errors from 233 to 221 — the diversity
is real but small, consistent with the 97.8 % agreement above.

---

## 6. Operating points — where the models actually differ

Threshold sweeps over the same predictions. This is the section that matters for
deployment, and it is invisible in an accuracy-only comparison.

| Target | Model | Threshold | Sens | Spec | Missed | False alarms |
|---|---|---|---|---|---|---|
| Sensitivity ≥ 98 % | CNN v2 | 0.9482 | 98.0 % | 81.34 % | 55 | 514 |
| Sensitivity ≥ 98 % | **DenseNet** | 0.8440 | 98.0 % | **90.24 %** | 55 | **269** |
| Sensitivity ≥ 99 % | CNN v2 | 0.9851 | 99.0 % | 66.13 % | 27 | 933 |
| Sensitivity ≥ 99 % | **DenseNet** | 0.9511 | 99.0 % | **81.49 %** | 27 | **510** |
| Specificity ≥ 98 % | **CNN v2** | 0.3028 | **92.92 %** | 98.0 % | **195** | 55 |
| Specificity ≥ 98 % | DenseNet | 0.2821 | 92.27 % | 98.0 % | 213 | 55 |
| Specificity ≥ 99 % | **CNN v2** | 0.1353 | **90.02 %** | 99.0 % | **275** | 27 |
| Specificity ≥ 99 % | DenseNet | 0.0779 | 88.71 % | 99.0 % | 311 | 27 |

**The curves cross.** At the high-sensitivity end — the screening-relevant end — DenseNet
dominates decisively: for the same 55 missed infections it raises **269 false alarms
against CNN v2's 514**, and for the same 27 missed infections, 510 against 933. That is
what the better ROC-AUC buys, and it is a far bigger practical difference than 0.13
accuracy points.

At the high-specificity end the ranking **reverses**: holding false alarms at 55, CNN v2
catches 18 more infections than DenseNet (195 missed vs 213). If a deployment is optimising
for very few false alarms, the small model is the better one.

Best accuracy reachable by threshold alone: CNN v2 **95.74 % @ 0.45**, DenseNet
**95.92 % @ 0.56** — both only ~0.15 points above their 0.5 defaults, so neither model is
badly mis-thresholded out of the box.

---

## 7. Calibration and confidence

| | Custom CNN v2 | DenseNet121 |
|---|---|---|
| ECE (10-bin) | 0.0122 | **0.0114** |
| Brier | 0.0355 | **0.0325** |
| Mean confidence | 0.9666 | 0.9660 |
| Images predicted at ≥ 0.9 confidence | 89.8 % | 89.6 % |
| Accuracy on those confident images | 98.02 % | **98.44 %** |
| Images at < 0.6 confidence ("uncertain") | 1.2 % | 2.1 % |

Both are well calibrated and neither is meaningfully overconfident. The difference that
matters for the triage pipeline: **DenseNet abstains more.** It routes 2.1 % of images into
the low-confidence band versus CNN v2's 1.2 %, and it is more reliable on what it *is*
confident about. For a GREEN/YELLOW/RED triage design where YELLOW goes to a human, that is
the desirable behaviour — but it also means DenseNet sends ~75 % more cases to review.

---

## 8. Training

| | Custom CNN v2 | DenseNet121 |
|---|---|---|
| Schedule | single stage | 2 stages (frozen head → full fine-tune) |
| LR selection | grid search 1e-3 / 1e-4 / 1e-5, 2 epochs each → **1e-3** | 1e-3 head, then 1e-4 full |
| Epochs run | 18 of 40 (EarlyStopping patience 5) | 3 frozen + 6 of 15 (patience 4) |
| Best epoch | 13 | stage-2 epoch 2 |
| Best val loss | 0.1362 | **0.1294** |
| Best val accuracy | 95.64 % | **95.77 %** |
| Search / warm-up time | 25.8 min (LR search) | 8.1 min (stage 1) |
| Main training time | 77.5 min | 69.2 min |
| **Total wall clock** | 103.3 min | **77.3 min** |

LR search results (2 epochs each): 1e-3 → val loss 0.2725; 1e-4 → 0.2908; 1e-5 → 0.7117
(val accuracy 59 %, clearly not converging). Selected on val *loss*, not val accuracy,
because 2-epoch accuracy ties are common on a balanced binary task.

**Full fine-tuning is what worked.** DenseNet's frozen-backbone warm-up plateaued at
91.34 % val accuracy; the very first full fine-tune epoch jumped to 95.08 %, and epoch 2
hit the final 95.77 %. This is the direct fix for the mistake that capped every ResNet50
attempt in this repo at 65–81 % — the best of those unfroze only `conv5_block`.

**Both overfit late.** CNN v2 reached 97.55 % train vs 94.95 % val by epoch 18. DenseNet
reached 99.42 % train vs 96.04 % val by stage-2 epoch 6. This is what motivated the
augmented Regime B runs.

> **DenseNet's shipped checkpoint is not its most accurate epoch.** Stage-2 epoch 6 hit
> 96.04 % val accuracy but with worse val loss (0.1721 vs 0.1294) because it had started
> memorising. `ModelCheckpoint` monitors `val_loss`, so epoch 2 shipped. That is the right
> trade for a project whose MC-Dropout and triage stages depend on calibrated
> probabilities, but switching the monitor to `val_accuracy` would recover that epoch if
> raw accuracy were the goal.

---

## 9. Cost, size and latency

Measured on the training machine (16 cores, no GPU, TF 2.17.1) by
`new things/analyze_deployment_cost.py`. MC-50 = wall-clock per image for a full 50-pass
MC-Dropout uncertainty estimate, which is what the deployed app actually runs.

| | Custom CNN v2 | DenseNet121 | Ratio |
|---|---|---|---|
| Params | 1,351,837 | 7,300,161 | 5.4× |
| `.h5` on disk | 16.5 MB | 88.6 MB | 5.4× |
| Weights | 5.61 MB | 30.54 MB | 5.4× |
| TFLite | 5.41 MB | 28.95 MB | 5.4× |
| TFLite int8 | **1.41 MB** | 7.68 MB | 5.4× |
| Single inference | **3.6 ms/img** | 11.6 ms/img | 3.2× |
| MC-Dropout (50 passes) | **345 ms/img** | 1,589 ms/img | 4.6× |
| Peak activation RAM | 512 KB | 625 KB | 1.2× |
| Train epoch (CPU) | 4.4 min | 13.1 min | 3.0× |

**The trade in one line:** DenseNet121 buys +0.13 accuracy points (not significant) and
+0.0038 ROC-AUC (significant) for 5.4× the size and 4.6× the MC-Dropout latency. At 1.6 s
per image for uncertainty estimation, DenseNet is borderline for an interactive app; CNN v2
at 345 ms is comfortable. Only CNN v2 fits a phone-sized int8 budget at 1.41 MB.

---

## 10. Regime B — the clean, augmented numbers

Both models retrained with augmentation on a proper three-way split, scored with 4-view TTA
on the untouched 5,510-image test set.

| | CNN v2 + aug + TTA | DenseNet + aug + TTA |
|---|---|---|
| Accuracy | 95.25 % | **95.75 %** |
| Accuracy 95 % CI | [94.66, 95.79] | [95.23, 96.28] |
| **ROC-AUC** | 0.9871 | **0.9955** |
| ROC-AUC 95 % CI | [0.9845, 0.9896] | **[0.9945, 0.9965]** |
| F1 (macro) | 0.9524 | **0.9575** |
| Sensitivity | **94.01 %** | 92.78 % |
| Specificity | 96.48 % | **98.73 %** |
| Missed infections | **165** | 199 |
| False alarms | 97 | **35** |
| Total errors | 262 | **234** |
| With tuned threshold | 95.26 % | **95.99 %** (96.57 % at the 98 %-sensitivity threshold 0.772) |

McNemar, DenseNet + aug vs CNN v2 + aug: 117 wins to 89, **p = 0.060 — not significant**,
mirroring the Regime A result.

**Augmentation did not improve DenseNet's accuracy** (95.75 % augmented vs 95.77 %
un-augmented, p = 0.876) — but it significantly improved **ranking**: ROC-AUC 0.9955
[0.9945, 0.9965] vs 0.9912 [0.9894, 0.9931], non-overlapping intervals. That better ranking
is what lets threshold tuning reach 96.6 %.

**Combined, they are the project's best model.** `0.25 × CNN v2 + 0.75 × DenseNet` with
4-view TTA at threshold 0.783: **96.66 % accuracy, 0.9948 ROC-AUC, 90 missed infections,
94 false alarms, 184 total errors** — significantly better than DenseNet + aug alone
(p = 0.019), though the margin is only 0.3–0.4 points and it costs running two models with
two separate preprocessing pipelines.

---

## 11. Recommendation

| Deployment constraint | Pick |
|---|---|
| Screening — minimise missed infections | **DenseNet121**, thresholded for sensitivity (~0.84 for 98 %). Half the false alarms of CNN v2 at the same miss count. |
| Interactive app with MC-Dropout uncertainty | **Custom CNN v2**. 345 ms vs 1,589 ms per image is the difference between responsive and not. |
| Mobile / offline / edge | **Custom CNN v2**. 1.41 MB int8 vs 7.68 MB. |
| Confirmatory test — minimise false alarms | **Custom CNN v2**. The curves cross; it catches more infections at ≥ 98 % specificity. |
| Best achievable accuracy, cost no object | **Ensemble** of both + TTA @ 0.783 (96.66 %). |

Do **not** pick DenseNet over CNN v2 on the accuracy column alone — that gap is noise
(p = 0.59). Pick it for the ROC-AUC, which is real and which is what pays off once the
threshold is moved off 0.5.

---

## 12. Reproducing

```bash
cd "new things"
python train_custom_cnn_v2.py      # LR search + full training  (~103 min CPU)
python train_densenet121.py        # 2-stage full fine-tune     (~77 min CPU)
python evaluate_new_models.py      # 4-way comparison -> reports/new_models_comparison.{json,md}
python train_aug.py                # Regime B: augmented retrains
python build_best_model.py         # TTA + ensemble weight + threshold search
python final_report.py             # bootstrap CIs + McNemar
python analyze_deployment_cost.py  # size and latency measurements
```

## 13. Sources

| Content | File |
|---|---|
| Per-class precision/recall/F1, ROC + PR curves, per-image predictions | `new things/reports/new_models_comparison.json` |
| Flat metric summary, all 11 models | `new things/reports/master_report.json` |
| Bootstrap CIs, McNemar tests, clean/biased labelling | `new things/reports/final_report.json` |
| Training histories | `new things/reports/custom_cnn_v2_history.json`, `densenet121_history.json` |
| Size and latency | `new things/deployment_cost_log.txt`, `new things/reports/final_comparison.json` |
| CPU cost that set the 96 px choice | `new things/timing_benchmark_log.txt` |
| Regime B and ensemble results | `new things/reports/best_model_results.json`, `new things/RESULTS.md` |
| Clinical operating points (ensemble) | `new things/reports/clinical_operating_points.json` |
| Full 11-model comparison | [`Model_Comparision.md`](Model_Comparision.md) |

Sections 5, 6 and 7 were computed directly from the stored `raw_preds` arrays; every other
figure is quoted from the files above.
