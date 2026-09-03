# Custom CNN v2 & DenseNet121 — results

Implementation of the two Tier-1 candidates from [`plan.md`](../plan.md). Both were
trained on the CPU-only machine (16 cores, no GPU, TF 2.17.1) and evaluated on the same
held-out 20% split (5,510 images) used by every earlier experiment in this repo.

## Headline result

Both new models beat both existing baselines on **every** metric.

| Model | Input | Accuracy | ROC-AUC | F1 (macro) | ECE |
|---|---|---|---|---|---|
| Custom CNN v1 (baseline) | 64px | 94.83% | 0.9804 | 0.9483 | 0.0166 |
| Custom CNN v1 retrained | 64px | 94.85% | 0.9865 | 0.9484 | 0.0195 |
| **Custom CNN v2** (residual+SE, from scratch) | 64px | **95.64%** | 0.9874 | 0.9564 | 0.0122 |
| **DenseNet121** (full fine-tune) | 96px | **95.77%** | **0.9912** | **0.9577** | **0.0114** |

For reference, the ResNet50 attempts this plan was written to move past:

| Model | Accuracy | ROC-AUC |
|---|---|---|
| ResNet50 demo (64px, frozen) | 65.9% | 0.714 |
| ResNet50 retrained (64px, frozen) | 70.8% | 0.787 |
| ResNet50 fine-tuned (160px, conv5 only) | 81.3% | 0.903 |

## Confusion matrices

Rows = true class, columns = predicted, order `[Parasitized, Uninfected]`.

| Model | Missed infections | False alarms | Total errors |
|---|---|---|---|
| Custom CNN v1 | 185 | 100 | 285 |
| Custom CNN v1 retrained | 189 | 95 | 284 |
| Custom CNN v2 | 154 | **86** | 240 |
| DenseNet121 | **140** | 93 | **233** |

"Missed infections" (a parasitized cell called uninfected) is the clinically dangerous
error. DenseNet121 cuts these by 24% versus the v1 baseline — 140 vs 185. Custom CNN v2
produces the fewest false alarms.

## What made the difference

`plan.md` diagnosed the ResNet50 failures as two specific mistakes; both fixes worked.

**Full fine-tuning, not just the last block.** The 81.3% ResNet50 unfroze only
`conv5_block`. DenseNet121 here unfroze all 427 backbone layers. The effect was visible
in a single epoch: the frozen-backbone warm-up reached 91.3% val accuracy, and the very
first full fine-tune epoch jumped to 95.1%.

**Extending the from-scratch recipe beats fighting domain transfer.** Custom CNN v2 —
1.35M parameters, no ImageNet weights, native 64px — reached 95.64%, beating every
transfer-learning attempt including DenseNet's frozen stage. It also trained in 77
minutes versus the 3.2 hours the ResNet50 fine-tune burned to reach 81.3%.

## Files

| File | Purpose |
|---|---|
| `model_v2.py` | Custom CNN v2 architecture |
| `train_custom_cnn_v2.py` | LR search + full training |
| `train_densenet121.py` | Two-stage full fine-tune |
| `evaluate_new_models.py` | Four-way comparison harness |
| `timing_benchmark.py` | CPU cost measurements used to size the runs |
| `run_chain.sh` | Chains DenseNet + evaluation after CNN v2 |
| `models/custom_cnn_v2_model.h5` | Trained CNN v2 (16 MB) |
| `models/densenet121_model.h5` | Trained DenseNet121 (~85 MB) |
| `reports/*_history.json` | Full training histories |
| `reports/new_models_comparison.{json,md}` | Evaluation results |
| `*_log.txt` | Raw training logs |

## Architecture notes

**Custom CNN v2** keeps the v1 philosophy and adds capacity: a stem conv, then four
stages of `residual block -> squeeze-and-excitation -> maxpool -> dropout` at widths
32/64/128/256. SE channel attention is included because the diagnostic signal is
fine-grained stain texture (chromatin dots/rings), which benefits from reweighting
texture-sensitive channels. `GlobalAveragePooling2D` and all dropout layers are
preserved, so Grad-CAM (`src/gradcam.py`) and MC-Dropout (`src/mc_dropout.py`) work
unchanged. Grad-CAM target layer: `stage4_se_scale` (4x4x256).

**DenseNet121** uses `densenet.preprocess_input` rather than the bare `1/255` rescale
the custom CNNs use — feeding a pretrained backbone the wrong input distribution wastes
the pretraining. The 80/20 split itself is untouched, so all four models are scored on
the identical 5,510 images. Grad-CAM target layer: `relu` (3x3x1024 at 96px).

## Training configuration

Both follow the original custom CNN protocol from `Scripts/build_notebook_02.py`:
`ImageDataGenerator(validation_split=0.2)`, no augmentation, batch 32, Adam,
binary crossentropy, `EarlyStopping(restore_best_weights=True)`, `ModelCheckpoint`,
`ReduceLROnPlateau`.

| | Custom CNN v2 | DenseNet121 |
|---|---|---|
| Params | 1,351,837 | 7,216,513 |
| LR | 1e-3 (grid-searched over 1e-3/1e-4/1e-5) | 1e-3 head, then 1e-4 full |
| Epochs | 18 of 40, best at 13 | 3 frozen + 6 of 15, best at stage-2 epoch 2 |
| Time | 77.5 min (+26 min LR search) | 77.3 min |

## Caveats

**The ECE column is internally consistent but not comparable to the 0.007 quoted in
`plan.md`.** All four values here come from the same 10-bin computation in
`evaluate_new_models.py`; the 0.007 figure elsewhere in the project uses a different
binning scheme and was measured after triage calibration. Compare the four values above
to each other, not to that number.

**DenseNet121's shipped checkpoint is not its most accurate epoch.** Stage-2 epoch 6
reached 96.04% val accuracy but with worse val loss (0.1721 vs 0.1294), because it had
started memorising — train accuracy was 99.42% by then. Since `ModelCheckpoint` monitors
`val_loss`, epoch 2 shipped. This is the right trade for this project, whose MC-Dropout
and triage-calibration stages depend on well-calibrated probabilities (`plan.md` rule 5),
but if raw accuracy is the goal, switching the monitor to `val_accuracy` would recover
that epoch.

**DenseNet121 ran at 96px, not the 128px upper end of `plan.md`'s suggested range.**
Measured cost on this CPU-only box was 27.5 min/epoch at 128px versus 13.1 at 96px,
putting a 15-epoch run past 10 hours. 96px is the obvious first retry given a GPU.

**No augmentation was used**, matching the established harness so numbers stay
comparable. Both models showed clear overfitting late in training (DenseNet reached
99.4% train vs 95.3% val), so augmentation is the most promising single change for a
further gain.

## Suggested next steps

1. **Ensemble the two** (`plan.md` item #9). They fail differently — CNN v2 makes fewer
   false alarms, DenseNet121 misses fewer infections — which is exactly the diversity
   that makes averaging or stacking pay. This is the cheapest remaining gain since both
   models already exist.
2. **Add augmentation** (rotation/flip/zoom) and retrain. Both models overfit, and cell
   patches have no canonical orientation, so flips and rotations are free label-preserving
   variety.
3. **Extend the winner through the full pipeline** before calling it a replacement —
   MC-Dropout uncertainty, Grad-CAM, triage calibration (`plan.md` rule 5). DenseNet121
   is ~5x larger than CNN v2, so its 50-pass MC-Dropout cost should be measured before
   it displaces the CNN in the deployed app.
