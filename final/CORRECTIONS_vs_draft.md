# Corrections — the current draft against the verified pipeline

Every quantitative claim in `Malaria_EST_Project.pdf` was re-derived from the 72/8/20 pipeline in `final/`. Most survive. The ones below do not, and each is given with the value that replaces it.

The single cause behind most of them: the draft's Methodology (Section 3.1) describes an 80/20 split with **no held-out test set**, where the same 20% validation holdout drove early stopping, checkpoint selection, threshold calibration *and* final reporting. Numbers measured that way are optimistically biased. Section 4 then mixes those rows into the same table as rows measured on a genuine three-way split, so Table 3 currently compares models under two different protocols.

---

## Must change

### 1. Abstract and Section 3.7 — the quantization claim

> "The quantized TFLite model achieves 3× compression with under 0.5% accuracy drop"

This holds for **CNN v2** (1.43 MB int8, -0.04 points, 3.8× compression) and **not** for DenseNet121, which loses **9.22 points** (95.64% → 86.42%) and agrees with its own float weights on only 89.51% of images.

`step5b_int8_diagnosis.py` settles why:

- Calibration set size is not the cause, and more of it does not help: the loss goes from 8.87 points at 200 images to 13.43 at 2000, so the scales are not being starved of data -- a wider observed range simply makes the per-tensor step coarser.
- Quantizing WEIGHTS to int8 and leaving activations in float costs 0.00 points at 7.68 MB (99.8% agreement with the float model). The weights are therefore not the problem: the entire loss comes from quantizing ACTIVATIONS, which is what DenseNet's concatenated feature maps make hard -- one scale and zero-point per tensor has to span channels drawn from many different depths.
- Deployment consequence: dynamic-range int8 gives the same file size as full-integer quantization with none of the loss, so it is the right target unless the hardware genuinely has no float unit.
- Allowing float fallback for the ops the converter cannot represent costs 14.34 points at 7.62 MB.

**Replacement wording:** full-integer quantization is near-free for the custom CNNs and unusable for a DenseNet-class backbone; for DenseNet121 use dynamic-range int8, which reaches the same file size with no measurable loss. See `tables/new/table_int8_diagnosis`.

### 2. Abstract — the ResNet50 baseline

> "a ResNet50 transfer-learning baseline attains 97.1% accuracy"

That figure comes from the biased 80/20 protocol and is not comparable to any other row. Re-measured cleanly, the repository's three existing ResNet50 checkpoints reach at best **81.3%** — and all three fed the ImageNet backbone `rescale=1/255` when those weights expect `resnet50.preprocess_input`, so the figure measured a preprocessing bug rather than the architecture. A clean retrain was started (`final/train_resnet50.py`) and stopped before completion, having already passed 96.7% inner-validation after one full fine-tuning epoch.

**Action:** either finish that retrain and quote the clean number, or drop ResNet50 from the abstract and Table 3 and state why. Quoting 97.1% next to clean-split rows is not defensible.

### 3. Section 3.5, Table 5, Conclusion — the triage protocol

> "τlow = 0.0061585 and τhigh = 0.014034 … GREEN 93.58% at 96.99%, YELLOW 3.19% at 65.91%, RED 3.23% at 66.29% … 6.42% of cases capture 43.6% of errors"

Those thresholds were calibrated on the same holdout they were then reported against. Recalibrated on inner-validation and measured on the untouched test set, the protocol is **stronger**, not weaker:

| Model | GREEN | GREEN acc. | YELLOW acc. | RED acc. | Flagged | Errors caught | Enrichment |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN v1 | 88.04% | 97.69% | 75.59% | 73.44% | 11.96% | 59.6% | 5.0× |
| CNN v2 | 88.51% | 97.87% | 82.64% | 66.30% | 11.49% | 59.7% | 5.2× |
| DenseNet121 | 88.19% | 98.81% | 80.45% | 57.89% | 11.81% | 75.9% | 6.4× |

Two things follow. First, the draft's concession that **"YELLOW and RED accuracy are nearly identical … MC Dropout variance does not finely rank the severity of error risk"** is no longer true — the zones now degrade monotonically for every model. Pinning BatchNorm to inference mode during sampling is what recovered the ranking; with `training=True` applied to the whole network, part of the measured σ² was an artifact of which images shared a batch. Second, the flagged population now catches far more: 75.9% of DenseNet121's errors in 11.81% of cases.

The threshold-selection rule also changed, and the reason is a finding worth one sentence in Section 3.5: calibrating τlow as "the loosest cut whose GREEN zone still reaches 97% accuracy" puts the threshold exactly on the accuracy boundary, so the inner-validation-to-test gap pushes straight through it. On CNN v1 that produced a GREEN zone covering 98.7% of the test set at 95.4% accuracy — missing the target it was calibrated for. The thresholds are now quantiles set by a review budget, and zone accuracy is a measured outcome.

### 4. Conclusion — the uncertainty/error correlation

> "the Pearson correlation between σ² and prediction error … is r = 0.318"

Recomputed: **r = 0.299** for CNN v1, 0.374 for CNN v2, 0.408 for DenseNet121. More useful than the correlation, and worth quoting instead, is the **error-detection AUC** — ranking test images by σ² alone to separate correct from incorrect predictions: **0.893 / 0.884 / 0.939** respectively. That is threshold-free and directly states what the triage protocol depends on.

### 5. Fig. 9 caption and Section 4.2 — the diffuseness claim

> "In false-negative cases, Grad-CAM attributions are diffuse — consistent with elevated σ²"

**The measured effect points the other way.** Tested within each predicted class on 25 images per outcome category, incorrect predictions have *more concentrated* heatmaps in every model-by-class cell, three of them significantly:

| Model | Predicted class | Correct | Wrong | p | Direction |
|---|---|---:|---:|---:|---|
| CNN v1 | Parasitized | 0.738 (n=34) | 0.701 (n=23) | 0.5747 | wrong MORE concentrated |
|  | Uninfected | 0.717 (n=33) | 0.641 (n=34) | 0.2030 | wrong MORE concentrated |
| CNN v2 | Parasitized | 0.698 (n=37) | 0.487 (n=26) | 0.0001 | wrong MORE concentrated |
|  | Uninfected | 0.959 (n=31) | 0.924 (n=31) | 0.0000 | wrong MORE concentrated |
| DenseNet121 | Parasitized | 0.873 (n=36) | 0.775 (n=28) | 0.0007 | wrong MORE concentrated |
|  | Uninfected | 0.947 (n=29) | 0.920 (n=32) | 0.1240 | wrong MORE concentrated |

The comparison has to be made within predicted class, because Grad-CAM explains the *predicted* class and evidence for `uninfected` is intrinsically spread over the whole cell while evidence for `parasitized` is a spot — so an uncontrolled comparison mostly measures which class was predicted.

**This is a better result than the original claim, not a worse one.** It says a wrong prediction does not look hesitant in its attribution map; it looks like a confident prediction aimed at the wrong feature. So an explanation heatmap cannot be used to spot the model's mistakes — which is exactly the gap MC Dropout fills, and it makes Sections 3.5 and 3.6 complementary rather than two separate contributions. The Novelty paragraph's claim of "closing the loop" between confidence and attribution needs rewriting on this basis.

### 6. Section 3.6 and Conclusion — the XAI agreement measure

> "for each of 10 test images, we check whether the region highlighted by Grad-CAM (top-20% of heatmap mass) overlaps with the SHAP region of equivalent mass"

Defining the region by attribution **mass** does not work as an agreement measure. The methods differ enormously in peakedness: on a 96px DenseNet121 input, Grad-CAM's top-20%-mass region covered 1,350 pixels against SHAP's 78, so the IoU was capped at 0.058 before any spatial comparison was made and every value fell below what should have been the chance floor. The measure is now the top-20% of **pixels** from each method, which makes both regions the same size and the null well defined at IoU = 0.111. Measured agreement now runs 0.137–0.285, above chance for every pair and every model. The sample is also 125 images per model for Grad-CAM and 10 for LIME/SHAP, not 10 overall.

---

## Should change

### 7. Section 3.1 — the split described is not the split used

> "The dataset is split 80/20 (train/validation) with stratification. No separate held-out test set is used … (22,046 train / 5,512 validation images)"

Section 4 already reports three-way-split results, so the Methodology contradicts the Results. Replace with: **72/8/20 — 19,844 train / 2,204 inner-validation / 5,510 held-out test**, stratified, with zero overlap asserted on every load. Early stopping, checkpoint selection, the decision threshold, the ensemble weight and both triage thresholds are fitted on inner-validation only. Note also that "5,512" and Table 3's "5,510" disagree; the correct count is 5,510.

The Section 5 limitation that "triage thresholds are calibrated and evaluated on the same validation holdout" can now be **deleted** — it has been fixed rather than disclosed.

### 8. Conclusion — the no-augmentation numbers

> "Custom Modified CNN … reaches 95.64%, and a fully fine-tuned DenseNet121 … reaches 95.77%, the latter cutting … missed-infection errors by 24% … (140 vs. 185)"

Those are the un-augmented, biased-protocol values. On the clean split the augmented models give **95.25%** (CNN v2) and **95.75%** (DenseNet121) at the 0.5 cutoff, with **165** and **199** missed infections. DenseNet121 does not reduce missed infections relative to the baseline at 0.5 — it trades them for far fewer false alarms (35 against 84). That trade is the interesting finding and is worth stating directly instead of the 24% claim.

### 9. Abstract and Table 3 — the ensemble headline

> "Their weighted-average ensemble reaches 96.66% accuracy and 0.9948 ROC-AUC"

**Reproduced almost exactly**: 96.64% accuracy, 91 missed, 94 false alarms at the 98%-sensitivity threshold (0.783), and ROC-AUC 0.9948. The weight search independently re-derived 0.25/0.75 on inner-validation. Keep the claim; it survives. Note only that this is the *screening* operating point — at its accuracy-optimal threshold the ensemble gives 96.13%.

### 10. Section 3.5 — MC Dropout timing

> "≈ 0.3s per image on GPU"

Measured here on CPU: about **0.7 s per image** end to end for DenseNet121 at T=50 including 4-view TTA. That is with an exact optimisation worth describing in the paper — because the ImageNet backbone contains no Dropout, the deterministic trunk runs once and only the stochastic head is replayed 50 times, which is **35× faster** than replaying the whole network and gives an identical distribution (verified numerically to max |diff| = 0).

### 11. Section 3.2 — "ResNet50 frozen layers do not allow stochastic forward passes"

This is true of the frozen backbone but overstates the general case: the classification head added on top carries Dropout, so MC Dropout *is* available for a transfer model — which is how DenseNet121 is given a triage row here. The sentence should be narrowed, since the paper now has uncertainty numbers for a transfer-learning model.

---

## Verified — quote as-is

- CNN v2 at 0.5: 95.25% accuracy, 165 missed, 97 false alarms, AUC 0.9871
- DenseNet121 at 0.5: 95.75% accuracy, 199 missed, 35 false alarms, AUC 0.9955 — the best ranking quality in the comparison
- CNN v2 vs DenseNet121 McNemar p = 0.0535 — not significant, as the draft states
- The two models fail on largely different images, which is why the ensemble helps: Jaccard overlap of their error sets is 0.43
- Dataset: 27,558 images, exactly 13,779 per class, single-site Giemsa-stained thin smears
- Ensemble weights 0.25 CNN v2 / 0.75 DenseNet121, fitted on inner-validation
