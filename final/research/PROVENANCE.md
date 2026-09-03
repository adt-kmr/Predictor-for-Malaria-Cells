# Provenance — what every number in this folder was measured on

**One split, one protocol, no exceptions.** Every figure, table and number in `research/` is computed on the 72/8/20 three-way split of the 27,558 NIH cell images. Nothing measured under the earlier 80/20 convention appears anywhere in this folder.

## The split

| Partition | Images | Share | Role |
|---|---:|---:|---|
| train | 19,844 | 72% | gradient updates only |
| inner-val | 2,204 | 8% | early stopping, checkpoint selection, decision thresholds, ensemble weight, triage thresholds |
| test | 5,510 | 20% | scored once, influenced no choice |

Stratified, exactly 50/50 Parasitized/Uninfected in every partition. Zero overlap between the three is asserted on every load rather than assumed. The assignment is pinned in `new things/reports/splits.json` and is read, never regenerated — a different library version could reorder it, and a model scored on a slightly different 5,510 images would not be comparable to the rows beside it.

## What was fitted where

This is the property that makes the numbers here usable. Under the earlier convention a single holdout drove early stopping, checkpoint selection, threshold calibration *and* final reporting, which inflates every figure measured that way. Here each of those is fitted on inner-validation, and the 5,510 test images were scored exactly once.

## Model provenance

| Model | Weights | Trained on | Params |
|---|---|---|---:|
| CNN v1 | `retrain_new_split/models/cnn_v1_new_split.keras` | the 72% train partition | 160,193 |
| CNN v2 | `new things/models/best_cnn_v2_aug.h5` | the 72% train partition | 1,351,837 |
| DenseNet121 | `new things/models/best_densenet_aug.h5` | the 72% train partition | 7,300,161 |
| Ensemble | — | weighted average, weight fitted on inner-validation | 8,651,998 |

## Source of every artifact

| Artifact | Produced by | Reads |
|---|---|---|
| classification tables, ROC, confusion matrices | `step2_evaluate.py` | `probs/*_probs.npz` — 4-view TTA over inner-val and test |
| triage tables and figures, risk-coverage | `step3_mcdropout.py` | `probs/*_mc.npz` — 50 MC Dropout passes, BatchNorm pinned |
| Grad-CAM / LIME / SHAP panels and agreement | `step4_xai.py` | test-set images, stratified by outcome |
| quantization tables and figures | `step5_tinyml.py`, `step5b_int8_diagnosis.py` | full test set; int8 calibration drawn from train only |
| training curves | `step6_figures.py` | per-model training histories from the same split |
| architecture summaries | `build_research.py` | the weights in `final/models/` |

Every one of those steps loads the split through `common.load_splits()`, which asserts the partition sizes and the absence of overlap before returning. There is no code path in this folder that reads a differently-split evaluation.

## Not included

- **ResNet50.** No clean-split ResNet50 exists yet: the retrain was stopped before completion and its partial checkpoint is quarantined in `final/models/_incomplete/`. The repository's three older ResNet50 checkpoints were trained under the previous convention, so including them here would violate the one-protocol rule this folder exists to enforce. Running `final/train_resnet50.py` produces one, after which every artifact here regenerates with a ResNet50 row.

- **Any figure or number from the earlier 80/20 experiments.** The comparison between those and these lives in `final/CORRECTIONS_vs_draft.md`, deliberately outside this folder.
