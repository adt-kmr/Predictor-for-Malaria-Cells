# Plan: Next DL Models to Try (Beyond Custom CNN and ResNet50)

## 1. Where things stand

**Baseline to beat — the custom CNN** (`src/model.py`, 64×64 input, 3 conv blocks + GAP):
- Validation accuracy: **~95%**
- ROC-AUC: high (near-ideal)
- ECE (calibration error): 0.007
- Triage-zone overall accuracy: **95.01%** on 5,510 held-out images

**What's already been tried — ResNet50 (3 variants, all on the same 20% validation split)**, from `reports/resnet_three_way_comparison.json`:

| Variant | Setup | Accuracy | ROC-AUC |
|---|---|---|---|
| `resnet50_model.h5` | 3-epoch demo, 64×64, frozen backbone | 65.9% | 0.714 |
| `resnet50_model_retrained.h5` | 30 epochs, 64×64, frozen backbone | 70.8% | 0.787 |
| `resnet50_model_finetuned.h5` | 160×160, `conv5_block` unfrozen | **81.3%** | 0.903 |

**Key takeaway:** every ResNet50 variant underperformed the custom CNN by 14–29 points, even after upscaling input to 160×160 and unfreezing the last residual block. This is a known failure mode for this exact dataset (NIH thin-blood-smear patches): ImageNet backbones are pretrained on natural photos of large-scale objects (edges, shapes, textures at object scale), while malaria cell patches are small, low-resolution, and the diagnostic signal is *fine-grained stain texture* (purple chromatin dots/rings) rather than object shape. Frozen or lightly-unfrozen ImageNet features transfer poorly to this domain, and heavy upsampling (64→160 px) introduces blur that further hides the signal.

**Implication for what to try next:** don't just swap in another giant ImageNet backbone with a frozen head — either (a) fine-tune transfer models **fully** (not just the last block) at their native or near-native resolution, or (b) lean into deeper/smarter models trained **from scratch** on this dataset, the way the winning custom CNN was.

---

## 2. Candidates, ranked by expected ROI

### Tier 1 — Highest confidence of matching/beating the CNN

**1. Custom CNN v2 (deeper/residual, trained from scratch — no ImageNet weights)**
- Same philosophy as the winning model, but add capacity: 4–5 conv blocks, add residual/skip connections within the custom architecture (not a pretrained ResNet), maybe squeeze-and-excitation blocks for channel attention.
- Lowest risk — extends a proven recipe rather than fighting a domain-transfer problem.
- Keep GlobalAveragePooling2D (needed for Grad-CAM parity with the existing XAI pipeline).

**2. DenseNet121 — fully fine-tuned, not frozen**
- Dense connectivity encourages feature reuse, which several published results on this exact NIH cell-images dataset show working well (often 96–97%+ when fully fine-tuned).
- Critical: unfreeze the **entire** network (or at least from `conv3_block` onward) and train at a resolution close to native cell size (96–128 px is a reasonable compromise between ImageNet expectations and avoiding heavy upsampling blur) — the same mistake that capped ResNet50 (partial unfreeze, small input) must be avoided here.

**3. MobileNetV2 / MobileNetV3-Small — fully fine-tuned**
- Much smaller than ResNet50 (fewer over-parameterized layers to fight domain mismatch), and directly useful for this project's existing edge-deployment story (TFLite / Raspberry Pi) if it matches CNN accuracy.
- Fine-tune the whole network; depthwise-separable convs tend to adapt faster to new domains with fewer epochs than ResNet50's heavier blocks.

### Tier 2 — Good candidates, moderate extra effort

**4. EfficientNetB0 (or EfficientNetV2-B0) — fully fine-tuned**
- Compound-scaled architecture, historically strong on this dataset in the literature when fully fine-tuned (not frozen-head).
- Same rule applies: full fine-tune, matched input resolution, don't repeat the ResNet50 mistake.

**5. Xception — fully fine-tuned**
- Depthwise separable convolutions throughout; several malaria-detection papers report Xception as a strong performer, sometimes edging out VGG/ResNet on this task.

**6. VGG16 — fully fine-tuned (classic baseline)**
- Simpler architecture than ResNet50, no residual/normalization quirks to fight; commonly used as a benchmark in malaria-cell papers and sometimes outperforms deeper transfer nets specifically because it's easier to fully fine-tune end-to-end.

### Tier 3 — Experimental / stretch goals

**7. Compact Convolutional Transformer (CCT) or a small Vision Transformer**
- ViTs are normally data-hungry, but CCT-style hybrids (conv tokenizer + small transformer) have shown competitive results on small/medium medical image datasets like this one (~27k images). Worth a time-boxed experiment, not a first choice.

**8. Capsule Network (CapsNet)**
- Explored in a few malaria-detection papers for better spatial-hierarchy encoding with fewer training samples. Higher implementation/training cost, uncertain payoff — treat as a stretch/exploratory item.

**9. Ensemble: Custom CNN + best transfer model**
- Once you have a second strong model (e.g., DenseNet121), a simple averaging or logistic-regression stacking ensemble with the original CNN could push past 95% and would also make an interesting extension of the MC-Dropout uncertainty story (diversity between architectures as an additional uncertainty signal).

---

## 3. Rules to follow this time (lessons from the ResNet50 attempts)

1. **Fine-tune fully, not just the last block.** The 81.3%-accuracy ResNet50 only unfroze `conv5_block`; that's the ceiling of "shallow" fine-tuning on this domain. Unfreeze from an earlier stage or the whole network for new attempts.
2. **Match resolution to the data, don't blindly upsample to 224×224.** Malaria cell patches are small (originally variable, resized to 64×64 for the CNN). Going straight to 224×224 wastes compute and blurs the exact texture cues (chromatin dots) that matter. Try 96–128 px as a middle ground and compare against native 64×64.
3. **Use the same 80/20 split, augmentation, and evaluation harness** already established (`ImageDataGenerator`, `validation_split=0.2`, `shuffle=False` for eval) so accuracy numbers are directly comparable to the CNN's 95% and ResNet50's numbers above. Reuse the pattern in `scratch/evaluate_resnet_three_way.py` for each new model.
4. **Track more than accuracy.** Report accuracy, ROC-AUC, F1, and confusion matrix at minimum, matching what's already computed for ResNet50, so a new model can be slotted into the same comparison table.
5. **If a model matches CNN accuracy, extend it to the full pipeline** (MC-Dropout uncertainty, Grad-CAM, triage calibration) before calling it a replacement — a model that matches raw accuracy but breaks Grad-CAM (e.g., no clean final conv layer) or is far slower for 50-pass MC-Dropout is a downgrade in practice.

---

## 4. Suggested execution order

1. Custom CNN v2 (from scratch, deeper/residual) — fastest to try, no domain-transfer risk.
2. DenseNet121, fully fine-tuned at 96–128 px.
3. MobileNetV2, fully fine-tuned — doubles as an edge-deployment candidate.
4. EfficientNetB0 and Xception, fully fine-tuned, if 1–3 haven't already matched the CNN.
5. VGG16 as a simpler fallback benchmark.
6. CCT / CapsNet / ensembling only if there's still a gap after Tier 1–2, or as exploratory side experiments.

For each: save history to `reports/<model>_history.json`, weights to `Models/<model>_model.h5`, and log training scripts under `scratch/train_<model>.py`, consistent with the existing ResNet50 experiment files already in this repo.
