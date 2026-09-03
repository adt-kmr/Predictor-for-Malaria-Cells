# `final/` — the complete model comparison behind the paper

Everything the manuscript reports about model performance, uncertainty, explainability and edge deployment is produced by the scripts in this folder, from the weights in `models/`, against one fixed data split. Generated 2026-08-30.

## The protocol, and why it matters

All 4 entries are scored on a **72 / 8 / 20 three-way split** of the 27,558 NIH cell images — 19,844 training, 2,204 inner-validation, 5,510 held-out test, exactly balanced 50/50 between Parasitized and Uninfected in every split.

The separation is the point. Early stopping, checkpoint selection, the decision threshold, the ensemble weight and the triage thresholds are **all** fitted on the inner-validation split. The 5,510 test images were scored once and influenced no choice.

This is the fix for a limitation the earlier draft had to disclose: the previous experiments trained on 80% and then used the same 20% for early stopping, checkpoint selection *and* final reporting. Those figures are optimistically biased, and the bias is measurable — the augmented DenseNet121 scored 97.55% on inner-validation and 95.75% on the held-out test, so roughly 1.8 points of the old headline came from selection alone.

Zero overlap between the three splits is asserted on every load, not assumed.

## The models compared

| Model | Params | Input | Preprocessing | Provenance |
|---|---:|---|---|---|
| **CNN v1** | 160,193 | 64x64 | `rescale` | `retrain_new_split/models/cnn_v1_new_split.keras` |
| **CNN v2** | 1,351,837 | 64x64 | `rescale` | `new things/models/best_cnn_v2_aug.h5` |
| **DenseNet121** | 7,300,161 | 96x96 | `densenet` | `new things/models/best_densenet_aug.h5` |
| **Ensemble** | 8,651,998 | per-member | per-member | weighted average of 0.25 x CNN v2 + 0.75 x DenseNet121, weight fitted on inner-val |

**ResNet50 is not in this comparison.** `train_resnet50.py` in this folder retrains it on the clean split with the same recipe DenseNet121 got, but that run was stopped by request and its partial checkpoint is quarantined in `models/_incomplete/`. The three ResNet50 checkpoints elsewhere in the repo are not substitutes: all were trained under the old 80/20 convention, so their numbers are both optimistically biased and computed on a different sample, and all three fed the ImageNet backbone `rescale=1/255` input when those weights expect `resnet50.preprocess_input`. The best of them reached 81.3%; the interrupted clean run had already passed 96.7% on inner-validation after a single full fine-tuning epoch, which is the evidence that the old figure measured the preprocessing rather than the architecture. Rerunning `train_resnet50.py` writes `models/resnet50_aug.keras` and every step below picks it up automatically.

## Classification results (held-out test, n=5,510)

| Model | Acc @0.5 | Acc @op | 95% CI | ROC-AUC | Sens. | Spec. | Missed | False alarms |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| CNN v1 | 94.85% | 94.85% | [94.23, 95.44] | 0.9865 | 91.94% | 97.75% | 222 | 62 |
| CNN v2 | 95.25% | 95.32% | [94.74, 95.88] | 0.9871 | 94.63% | 96.01% | 148 | 110 |
| DenseNet121 | 95.75% | 95.83% | [95.28, 96.37] | 0.9955 | 92.96% | 98.69% | 194 | 36 |
| **Ensemble** | 95.97% | **96.13%** | [95.57, 96.62] | 0.9948 | 93.76% | 98.51% | 172 | 41 |

`@op` is each model's accuracy-optimal threshold, fitted by grid search on inner-validation. Intervals are percentile bootstrap over 2,000 resamples of the test set.

### The clinical operating point

The table above compares models on classification quality. A screening deployment asks a different question — how much specificity does each model give up to reach a fixed sensitivity? At a 98%-sensitivity target fitted on inner-validation:

| Model | Threshold | Accuracy | Sensitivity | Missed | False alarms |
|---|---:|---:|---:|---:|---:|
| CNN v1 | 0.880 | 92.69% | 96.55% | 95 | 308 |
| CNN v2 | 0.940 | 92.78% | 96.62% | 93 | 305 |
| DenseNet121 | 0.771 | 96.55% | 95.72% | 118 | 72 |
| Ensemble | 0.783 | 96.64% | 96.70% | 91 | 94 |

The cost of sensitivity is not uniform across models, and that is exactly why the accuracy table above does not use these thresholds: doing so would rank models by how expensive their sensitivity is rather than by how well they classify.

**Read the intervals before the ranking.** They are roughly ±0.5 points wide at this sample size, so accuracy gaps under about a point are not resolvable. The McNemar table (`tables/table8_significance.md`) says which differences survive a paired test:

- CNN v1 vs Ensemble — p = 0.0000 (51 / 113 discordant) — **significant**
- CNN v1 vs DenseNet121 — p = 0.0005 (76 / 126 discordant) — **significant**
- CNN v2 vs Ensemble — p = 0.0016 (57 / 97 discordant) — **significant**
- CNN v1 vs CNN v2 — p = 0.0334 (38 / 60 discordant) — **significant**
- CNN v2 vs DenseNet121 — p = 0.0535 — not significant
- DenseNet121 vs Ensemble — p = 0.0884 — not significant

### The error asymmetry

A missed infection (a parasitized cell called uninfected) is the clinically expensive error; a false alarm costs a second look. Accuracy prices them identically, so they are counted separately throughout. At its operating point **CNN v2 misses the fewest infections (148)**, and **Ensemble has the highest accuracy (96.13%)**.

The ensemble works because its members fail on largely different images: the Jaccard overlap of their error sets is only 0.43 (150 shared errors out of 346 distinct). Averaging correlated models buys nothing; averaging these two does.

### What test-time augmentation bought

| Model | Single view | 4-view TTA | Gain |
|---|---:|---:|---:|
| CNN v1 | 94.94% | 94.85% | -0.09 pts |
| CNN v2 | 95.23% | 95.25% | +0.02 pts |
| DenseNet121 | 95.64% | 95.75% | +0.11 pts |
| Ensemble | 95.86% | 95.97% | +0.11 pts |

Cell patches have no canonical orientation, so averaging over the four dihedral flips is a free variance reduction — but it costs 4x inference for a fraction of a point. Keep it for batch scoring; drop it if latency binds.

## MC Dropout uncertainty and clinical triage

T = 50 stochastic forward passes with Dropout live at inference. Two corrections relative to the earlier analysis:

1. **BatchNorm is pinned to inference mode.** `training=True` also switches BatchNormalization to batch statistics, which makes a prediction depend on which other images share its batch — so part of the measured variance was an artifact of batching rather than epistemic uncertainty. Only Dropout is sampled here.

2. **Both thresholds are fitted on inner-validation.** The earlier run calibrated them on the same holdout it then reported zone accuracies for.

| Model | Zone | Count | % of test | Accuracy | Mean sigma^2 | Share of errors |
|---|---|---:|---:|---:|---:|---:|
| CNN v1 | GREEN | 4851 | 88.04% | 97.69% | 4.88e-04 | 40.4% |
|  | YELLOW | 467 | 8.48% | 75.59% | 1.16e-02 | 41.2% |
|  | RED | 192 | 3.48% | 73.44% | 4.11e-02 | 18.4% |
| CNN v2 | GREEN | 4877 | 88.51% | 97.87% | 2.56e-04 | 40.3% |
|  | YELLOW | 363 | 6.59% | 82.64% | 4.24e-03 | 24.4% |
|  | RED | 270 | 4.90% | 66.30% | 1.20e-02 | 35.3% |
| DenseNet121 | GREEN | 4859 | 88.19% | 98.81% | 1.36e-05 | 24.1% |
|  | YELLOW | 404 | 7.33% | 80.45% | 1.47e-03 | 32.8% |
|  | RED | 247 | 4.48% | 57.89% | 6.22e-03 | 43.2% |

The number that justifies the protocol is the **error enrichment** — what share of the model's mistakes land in the small slice sent to a human:

- **CNN v1** — routing 11.96% of cases to review catches 59.6% of all 277 errors (**5.0x enrichment**); ranking by sigma^2 alone detects errors at AUC 0.893.
- **CNN v2** — routing 11.49% of cases to review catches 59.7% of all 258 errors (**5.2x enrichment**); ranking by sigma^2 alone detects errors at AUC 0.884.
- **DenseNet121** — routing 11.81% of cases to review catches 75.9% of all 241 errors (**6.4x enrichment**); ranking by sigma^2 alone detects errors at AUC 0.939.

## Explainability

Grad-CAM, LIME and SHAP on the **same** stratified set of 125 test images for every model, so the panels compare models rather than comparing images. All three explain the model's **predicted** class.

Agreement is measured, not asserted. Each attribution is resampled to a common per-pixel grid, its highest-attribution 20% of **pixels** is taken as that method's evidence region, and the regions are compared by IoU. Equal-size regions are what makes the null well defined — two independent regions of that size overlap with expected IoU **0.111**, and that is the number every entry below should be read against. Defining the region by attribution *mass* instead, which is the intuitive choice, does not work: the methods differ so much in peakedness that Grad-CAM's mass region ran to 1,350 pixels against SHAP's 78, capping the IoU at 0.058 before any spatial comparison was made.

| Model | Grad-CAM map | GC vs SHAP | GC vs LIME | LIME vs SHAP |
|---|---|---:|---:|---:|
| CNN v1 | 16x16 | 0.159 | 0.285 | 0.158 |
| CNN v2 | 8x8 | 0.148 | 0.249 | 0.143 |
| DenseNet121 | 3x3 | 0.163 | 0.189 | 0.175 |

The Grad-CAM map column is a real caveat rather than a detail: the 96px backbones produce a 3x3 feature map, so their heatmaps cannot localise anything smaller than a third of the cell no matter how well the model works. The 64px custom CNNs are the ones whose explanations are spatially informative.

### Does Grad-CAM go diffuse when the model is wrong?

The manuscript currently states that on false negatives the Grad-CAM attributions spread out. Tested properly, **the opposite is true** — and the test has to be done carefully, because the obvious version of it is confounded. Grad-CAM explains the model's *predicted* class, and evidence for `uninfected` is intrinsically spread across the whole cell while evidence for `parasitized` is a spot. Comparing missed infections against correctly-classified parasitized cells therefore mostly measures which class was predicted. The comparison below is made **within** each predicted class, on 25 images per outcome category.

| Model | Predicted class | Correct | Wrong | p | Direction |
|---|---|---:|---:|---:|---|
| CNN v1 | Parasitized | 0.738 (n=34) | 0.701 (n=23) | 0.5747 | wrong MORE concentrated |
|  | Uninfected | 0.717 (n=33) | 0.641 (n=34) | 0.2030 | wrong MORE concentrated |
| CNN v2 | Parasitized | 0.698 (n=37) | 0.487 (n=26) | 0.0001 | wrong MORE concentrated |
|  | Uninfected | 0.959 (n=31) | 0.924 (n=31) | 0.0000 | wrong MORE concentrated |
| DenseNet121 | Parasitized | 0.873 (n=36) | 0.775 (n=28) | 0.0007 | wrong MORE concentrated |
|  | Uninfected | 0.947 (n=29) | 0.920 (n=32) | 0.1240 | wrong MORE concentrated |

In 6 of 6 model-by-class cells the incorrect predictions have **more concentrated** heatmaps than the correct ones, 3 of them significantly (two-sided Mann-Whitney). Entropy is a diffuseness measure, so lower means more focused.

The reading is that a wrong prediction does not look uncertain in its attribution map — it looks like a confident prediction aimed at the wrong feature. That is a useful negative result rather than a disappointment: it says an explanation heatmap cannot be used to spot the model's mistakes, which is exactly the gap MC Dropout fills (ranking by sigma^2 alone detects errors at AUC 0.88-0.94, above). Explainability and uncertainty are answering different questions here, and the paper is stronger for saying so than for claiming the heatmaps flag their own failures.

For scale, the confound being controlled for — the diffuseness gap between the two predicted classes — is CNN v1 -0.045, CNN v2 +0.331, DenseNet121 +0.102. Where that exceeds the correct-versus-wrong difference, an uncontrolled comparison is measuring the predicted class rather than correctness.

## TinyML / edge deployment

Each model converted to TFLite at three precisions and scored on the **full** test set — a claim about a half-point accuracy drop cannot be made on a sample. The int8 calibration set is drawn from the training split only, so the deployed artifact never sees test data.

| Model | Precision | Size (MB) | vs float32 | Accuracy | Delta | ms/img | 50-pass MC |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN v1 | float32 | 0.645 | 1.0x | 94.94% | -0.00 pts | 2.32 | 116 ms |
|  | float16 | 0.328 | 2.0x | 94.94% | -0.00 pts | 0.67 | 33 ms |
|  | int8 | 0.184 | 3.5x | 93.96% | -0.98 pts | 1.92 | 96 ms |
| CNN v2 | float32 | 5.407 | 1.0x | 95.23% | -0.00 pts | 0.95 | 47 ms |
|  | float16 | 2.719 | 2.0x | 95.25% | +0.02 pts | 0.99 | 49 ms |
|  | int8 | 1.435 | 3.8x | 95.19% | -0.04 pts | 0.79 | 39 ms |
| DenseNet121 | float32 | 28.953 | 1.0x | 95.64% | -0.00 pts | 4.62 | 231 ms |
|  | float16 | 14.569 | 2.0x | 95.66% | +0.02 pts | 4.20 | 210 ms |
|  | int8 | 7.622 | 3.8x | 86.42% | -9.22 pts | 3.07 | 154 ms |

The last column is the honest cost of the uncertainty estimate on edge hardware: MC Dropout genuinely costs T=50 forward passes, and that multiplier applies to whichever model is deployed.

### The model that wins on accuracy is not the one that deploys

Full-integer quantization is essentially free for the custom CNNs and **costs DenseNet121 9.22 accuracy points** — from 95.64% down to 86.42%, agreeing with its own float weights on only 89.51% of images. A drop that large is usually a conversion mistake, so `step5b_int8_diagnosis.py` tested the alternatives directly:

- Calibration set size is not the cause, and more of it does not help: the loss goes from 8.87 points at 200 images to 13.43 at 2000, so the scales are not being starved of data -- a wider observed range simply makes the per-tensor step coarser.
- Quantizing WEIGHTS to int8 and leaving activations in float costs 0.00 points at 7.68 MB (99.8% agreement with the float model). The weights are therefore not the problem: the entire loss comes from quantizing ACTIVATIONS, which is what DenseNet's concatenated feature maps make hard -- one scale and zero-point per tensor has to span channels drawn from many different depths.
- Deployment consequence: dynamic-range int8 gives the same file size as full-integer quantization with none of the loss, so it is the right target unless the hardware genuinely has no float unit.
- Allowing float fallback for the ops the converter cannot represent costs 14.34 points at 7.62 MB.

So the paper's `4x compression for under half a point' claim holds — but for **CNN v2** in the full-integer path (1.44 MB, -0.04 points), and for DenseNet121 only via weight-only quantization. Full-integer quantization of a DenseNet-class backbone is not a viable deployment target.

## Figure index

| Figure | Where it goes |
|---|---|
| `fig01_dataset_split.png` / `.pdf` | Section 3.1 — the 72/8/20 split and class balance |
| `fig02_sample_images.png` / `.pdf` | Section 3.1 — sample cells from both classes |
| `fig03_training_curves.png` / `.pdf` | Section 3.4 — inner-validation loss and accuracy |
| `fig04_roc_pr_curves.png` / `.pdf` | Section 4.1 — ROC and precision-recall, all models |
| `fig05_confusion_matrices.png` / `.pdf` | Section 4.1 — confusion matrices at each operating point |
| `fig06_accuracy_with_ci.png` / `.pdf` | Section 4.1 — accuracy and AUC with bootstrap intervals |
| `fig07_error_breakdown.png` / `.pdf` | Section 4.1 — missed infections vs false alarms |
| `fig08_threshold_sweep.png` / `.pdf` | Section 4.1 — the threshold trade-off |
| `fig09_calibration.png` / `.pdf` | Section 4.1 — reliability diagram and ECE |
| `fig10_cost_vs_accuracy.png` / `.pdf` | Section 5 — accuracy against size and latency |
| `fig11_significance_and_overlap.png` / `.pdf` | Section 4.1 — McNemar and error complementarity |
| `fig12_uncertainty_vs_confidence.png` / `.pdf` | Section 4.1 / 3.5 — uncertainty vs confidence |
| `fig13_triage_zones.png` / `.pdf` | Section 4.1 — the three-zone triage protocol |
| `fig14_uncertainty_distribution.png` / `.pdf` | Section 3.5 — sigma^2 split by correctness |
| `fig15_xai_agreement.png` / `.pdf` | Section 4.2 — cross-method agreement and diffuseness |
| `fig16_tinyml.png` / `.pdf` | Section 3.7 — quantization footprint, accuracy and latency |
| `fig17_risk_coverage.png` / `.pdf` | Section 4.1 — risk-coverage curve, the threshold-free form of the triage argument |
| `xai_gradcam_all_models.png` / `.pdf` | Section 4.2 — Grad-CAM, all models, same images |
| `xai_methods_<model>.png` / `.pdf` | Section 4.2 — Grad-CAM / LIME / SHAP per model |

Every figure is written as both PNG (for this README) and PDF (vector, for LaTeX). Tables are in `tables/` as GitHub Markdown and as `booktabs` LaTeX bodies ready to paste.

## Reproducing this

TensorFlow does not run on the host — Windows Smart App Control blocks its unsigned extension modules (CodeIntegrity 3077), and the policy cannot be turned off without reinstalling the OS. Everything therefore runs in a container, where the same build is Linux code.

```powershell
cd final
.\run.ps1 -BuildOnly                     # build the image
.\run.ps1 -Script train_resnet50.py      # ~4 h, only needed once
.\run.ps1                                # steps 1-6, in order
.\run.ps1 -Script step4_xai.py           # or one step at a time
```

| Script | What it owns |
|---|---|
| `common.py` | the split, the model registry, metrics, the figure style |
| `train_resnet50.py` | the ResNet50 retrain on the clean split |
| `step1_collect_models.py` | copies the weights in and verifies each one loads |
| `step2_evaluate.py` | all probabilities, metrics, CIs, McNemar, ensemble fit |
| `step3_mcdropout.py` | MC Dropout, triage calibration, error enrichment |
| `step4_xai.py` | Grad-CAM, LIME, SHAP and their agreement |
| `step5_tinyml.py` | TFLite conversion, size, latency, accuracy drop |
| `step5b_int8_diagnosis.py` | why DenseNet121 cannot be fully int8-quantized |
| `step6_figures.py` | every figure and table — computes nothing new |
| `serve.py` | the single inference path the Gradio UI and the REST API both import: model, decision threshold, triage cuts and XAI, all read from the JSON above rather than retyped |
| `make_readme.py` | this file |
| `check_format_strings.py` | pre-flight guard against %-format argument mismatches, which parse cleanly and fail only at the end of a long run |

Steps 2–5 cache their expensive outputs (`probs/*.npz`), and the cache is invalidated whenever a weights file is newer than it — so rerunning after retraining one model rescores that model and reuses the rest.

## Serving it

`serve.py` is the one inference path, and `app/` imports it. That split matters, because the deployment had drifted from the paper in ways invisible from either side: it loaded a model trained under the old 80/20 convention, classified at a fixed 0.5 cutoff, ran 20 MC Dropout passes against thresholds calibrated at 50, and read triage cuts from a file whose two thresholds were equal — which makes the YELLOW zone mathematically empty. Every one of those was a constant retyped in the serving code instead of read from the artifact that produced it, so `serve.py` reads all of them from `reports/` and there is nothing left to keep in sync.

```powershell
docker run --rm -p 7860:7860 -v "${PWD}:/work" -w /work/app malaria-final:tf2.17.1 python gradio_app.py   # UI
docker run --rm -p 8000:8000 -v "${PWD}:/work" -w /work/app malaria-final:tf2.17.1 python api.py          # REST
```

A `/predict` call costs about 0.7 s — 50 MC Dropout passes plus 4-view TTA. Explanations are opt-in because the three differ by an order of magnitude in cost (Grad-CAM ~0.6 s, SHAP ~6 s, LIME ~10 s), which makes the deployable position Grad-CAM on every read and the other two when a specific case is being audited. See `app/README.md`.

## Known limitations

- DenseNet121 runs at 96x96, not its native 224x224. That is a compute compromise, and it costs a 3x3 final feature map — which caps Grad-CAM's spatial resolution as noted above, and is the main reason its heatmaps cannot localise a parasite as precisely as the 64px custom CNNs can.

- **There is no transfer-learning baseline other than DenseNet121.** The ResNet50 retrain was stopped before completion, so the architecture comparison currently rests on two from-scratch CNNs and one fine-tuned backbone. Finishing `train_resnet50.py` would close that gap; the numbers from the interrupted run suggest it would land close to DenseNet121.

- The NIH dataset is single-site. Distribution shift to other microscopes or staining protocols would affect both accuracy and, more importantly, the calibration the triage thresholds depend on.

- MC Dropout is a per-network property, so the ensemble has no triage row: averaging two networks' means would conflate epistemic uncertainty with inter-model disagreement, which is a different quantity.

- The sensitivity-targeted thresholds undershoot slightly on test (a 98% inner-validation target does not land at exactly 98% on the test set), so treat them as approximate.
