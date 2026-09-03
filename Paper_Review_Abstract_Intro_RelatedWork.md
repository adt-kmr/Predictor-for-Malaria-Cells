# Paper review — Abstract, Introduction, Related Work

Checked against the actual state of this repository (code, committed JSON artefacts,
`Model_Comparision.md`, `new things/RESULTS.md`, `CNNv2_vs_DenseNet121.md`) as of the
current `main`. Every claim below names the file it was verified against.

Verdict: **the three sections are internally coherent but describe an earlier version of
this project.** Four claims are unsupported by any code or artefact in the repo, one is a
factual error, and the framing under-sells roughly half the work that has since been done.
Fixes are grouped by severity.

---

## A. Must fix — claims not supported by the repository

### A1. "less than 0.5% accuracy drop" for the quantized model is never measured

*Abstract, §3.7, Conclusion (Deployment).*

`src/optimize_model.py` converts the model and prints **file sizes only**. It never runs
the TFLite interpreter over the validation set. `new things/analyze_deployment_cost.py`
and `new things/final_comparison.py` likewise measure size and latency, not accuracy.
There is no artefact anywhere in `reports/` or `new things/reports/` holding a quantized
accuracy number.

The 4x figure *is* supported: `new things/reports/master_report.json` gives CNN v1 at
0.699864 MB float weights vs 0.17904 MB int8 = **3.9x**.

Two options:

- **Measure it** — load `Models/model_quantized.tflite`, score the same 5,510 images, and
  report the real delta. This is ~20 lines and makes the claim defensible.
- **Drop it** — say "a 4x size reduction" and stop there. Do not keep an unmeasured
  accuracy claim in the Abstract.

Related: `optimize_model.py` uses `tf.lite.Optimize.DEFAULT` with **no
`representative_dataset`**. That is *dynamic-range* (weights-only) quantization, not full
integer quantization — activations stay float32. The Abstract's "quantized TFLite model"
is fine; §3.7 and the Conclusion's "post-training **integer** quantization ... float32 to
int8" overstate what the code does.

### A2. The XAI methods are not actually cross-validated against each other

*Abstract ("validated against each other"), Introduction contribution 2 ("A cross-validated
XAI analysis using Grad-CAM, LIME, and SHAP"), §3.6, Conclusion.*

What the repo contains:

- `Notebooks/04_XAI.ipynb` — Grad-CAM and SHAP, compared **qualitatively** in two markdown
  cells. The SHAP explain set is 5 images (`correct_para[:2] + correct_uninf[:2] +
  false_pos[:1]`), not 10.
- `Notebooks/LIME_test.ipynb` — LIME on **one image**, and it loads a *different*
  checkpoint (`Models/best_CNN_for_Malaria_classifier.keras`), not the deployed
  `Models/best_model.h5` that every other result in the paper uses.
- **No overlap metric exists.** A repo-wide grep for `overlap` / `iou` / `top_20` /
  `agreement` returns only the statistical-CI discussions in the comparison docs. The
  "top-20% of Grad-CAM heatmap mass overlaps the equivalent-mass SHAP region across 10
  images" check described in §3.6 and quoted again in the Conclusion is not implemented
  anywhere.

Either implement the overlap metric (it is genuinely cheap — threshold both maps at their
80th percentile and report IoU over the 10 images) or rewrite the claim as what it is: a
**qualitative** three-method comparison, with LIME as a single-image illustration. As
written, the Abstract and contribution 2 both overclaim.

### A3. GREEN zone does not reach the stated >= 97%

*Abstract ("calibrated so that the high-confidence zone attains >= 97% accuracy"), §3.5
(GREEN constraint "accuracy >= 97%").*

Recomputed directly from `results/uncertainty_results.csv` at the paper's own thresholds
(tau_lo = 0.0061585, tau_hi = 0.014034):

| Zone | n | % | Accuracy | Mean sigma^2 | Errors |
|---|---|---|---|---|---|
| GREEN | 5,156 | 93.58% | **96.99%** | 0.000568 | 155 |
| YELLOW | 176 | 3.19% | 65.91% | 0.009482 | 60 |
| RED | 178 | 3.23% | 66.29% | 0.028100 | 60 |

96.99% is not >= 97%. Table 5 is correct; the Abstract and the §3.5 constraint are the
things that need softening — write "approximately 97%", or state the constraint as the
*target* of the grid search and 96.99% as the achieved value.

### A4. WHO figures are attributed to the wrong year and the wrong report

*Introduction, paragraph 3: "the World Health Organization estimating 241 million cases and
627,000 deaths in 2022 [16]", citing World malaria report 2023.*

241 million cases / 627,000 deaths are the **2020** figures, from the *World Malaria Report
2021*. Reference [16] is the 2023 report, which covers 2022 and gives **249 million cases
and 608,000 deaths**.

Fix: either update the numbers to 249 million / 608,000 for 2022 and keep [16], or better,
cite the current edition — the *World Malaria Report 2024* reports 263 million cases and
597,000 deaths for 2023. Submitting in 2026 with 2020 numbers mislabelled as 2022 is the
kind of thing a reviewer notices in the first paragraph.

---

## B. Should fix — the sections describe a smaller project than the one that exists

The Abstract and Introduction were written around a single CNN. The repository now contains
**12 evaluated configurations** across two evaluation regimes, and none of it appears
before Section 3.2.

### B1. The Abstract's headline number is now the project's *weakest* result

The Abstract sells "94.8% on the validation set, AUC 0.99". That is Custom CNN v1. The
repository's actual headline, from `new things/reports/final_comparison.json` and
`new things/RESULTS.md`:

| | Abstract today | Repository best |
|---|---|---|
| Model | Custom CNN v1 | Ensemble (0.25 x CNN v2 + 0.75 x DenseNet121, both augmented) + 4-view TTA @ thr 0.783 |
| Accuracy | 94.8% | **96.66%** |
| ROC-AUC | 0.99 | **0.9948** |
| Missed infections | 185 | **90** |
| Evaluation | 20% split reused for early stopping, checkpointing *and* reporting | genuinely held-out test set |

It is also inconsistent with the paper's own Table 3, which already lists CNN v2 at 95.64%
and DenseNet121 at 95.77%. The Abstract should carry the best defensible number and note
that the uncertainty pipeline runs on the CNN.

### B2. "on the validation set" is no longer the right description

`new things/splits.py` builds a **three-way split** — train 19,844 / inner-val 2,204 / test
5,510, seed 42, zero overlap verified, with the test set being byte-for-byte the original
20% holdout. The augmented, distilled and ensemble runs all use it.

This directly contradicts §3.1 ("No separate held-out test set is used") and the third
limitation in §5 ("no independent held-out test set ... Future work should introduce a
strict three-way split"). That future work is **done**. The Abstract should say held-out
test set for the models evaluated under the clean regime, and the paper needs to
distinguish the two regimes rather than deny the second exists.

### B3. Neither the Abstract nor the Introduction mentions the model comparison at all

Missing from both, despite occupying §3.2, Table 3 and Table 4: Custom CNN v2
(residual + SE, 1.35M params, from scratch), DenseNet121 (full 427-layer fine-tune), three
ResNet50 variants, augmentation, 4-view TTA, weighted ensembling, knowledge distillation,
and bootstrap CIs + McNemar significance testing across all 11 models
(`new things/final_report.py`).

Add a sentence to the Abstract and a fourth contribution to the Introduction. Suggested:

> 4. A controlled comparison of twelve model configurations under a strict three-way split,
>    with bootstrap confidence intervals and McNemar paired tests, quantifying which
>    reported gains on this benchmark are statistically real and which fall inside noise.

### B4. The strongest empirical finding in the project is absent from all three sections

From `Model_Comparision.md` §2 and `new things/RESULTS.md`: augmented DenseNet121 scored
**97.55% on inner-validation but 95.75% on the held-out test set** — a **1.9-point drop
from checkpoint-selection leakage alone**, on the same architecture and the same data.

That is a measured, quantified caution about how essentially the entire malaria
classification literature (including this paper's own earlier tables) reports results. It
belongs in Related Work as the framing for the "95-99% range" paragraph, and it is a more
distinctive contribution than the triage protocol. Right now it appears nowhere in the
paper.

### B5. Contribution 1's clinical framing is weaker than what the project measured

`new things/clinical_threshold.py` produced sensitivity-targeted operating points
(`reports/clinical_operating_points.json`) and found that an accuracy-optimal threshold
causes a **clinical regression** — 172 missed infections vs the un-augmented model's 140,
because an accuracy objective prices a missed infection and a false alarm identically.
Re-targeting to 98% sensitivity fixed it *and* improved accuracy (96.66%, 90 missed).

The Introduction's motivation paragraph argues exactly this point in the abstract, then
never cashes it out. One clause in the Abstract would.

---

## C. Related Work — specific gaps

### C1. Missing citations for architectures the paper now uses

ResNet is cited [4] (He et al.). Not cited anywhere:

- **DenseNet** — Huang, Liu, Van Der Maaten, Weinberger, *Densely Connected Convolutional
  Networks*, CVPR 2017. DenseNet121 is in Table 3, Table 4, §3.2 and the Conclusion.
- **Squeeze-and-Excitation** — Hu, Shen, Sun, *Squeeze-and-Excitation Networks*, CVPR 2018.
  §3.2 explains at length why SE attention was chosen for CNN v2.
- **Knowledge distillation** — Hinton, Vinyals, Dean, arXiv 2015. Only needed if the
  distillation experiment is written up; §3.3 currently dismisses distillation as "not
  judged to be justified", which the repo contradicts — it was run
  (`new things/train_distill.py`, 18 epochs / 60.8 min) and it did not pay off. Reporting
  the negative result is more useful than the current hand-wave.

Describing an architecture without citing its originating paper is a reliable reviewer
complaint.

### C2. Reference [18] (Zhu et al. 2010) is a poor fit for the paragraph it sits in

It appears in *Malaria Classification Landscape* as evidence that "uncertainty signals carry
diagnostic value in classification settings". It is an active-learning paper in *IEEE
Transactions on Audio, Speech, and Language Processing* — not imaging, not medical, not
malaria. Either move it into the MC Dropout paragraph as generic prior art on
uncertainty-based sampling, or replace it with an uncertainty-driven active learning result
in medical imaging.

### C3. The load-bearing novelty claim rests on an absence-of-evidence argument

*Related Work, Research Gap; repeated in Introduction, Novelty.* The claim that uncertainty
quantification "has not yet been extended to malaria" is supported entirely by malaria being
absent from Abdullah et al.'s review [1]. Absence from one survey is not absence from the
literature, and a reviewer who finds one Bayesian-CNN malaria paper sinks the framing.

This cannot be checked from the repository. Before submission, run a targeted search
(*"malaria" + "Bayesian" / "MC dropout" / "uncertainty" / "conformal"*) and hedge the
phrasing to something survivable: *"we are not aware of prior work that calibrates MC
Dropout variance into an explicit clinical triage protocol on a malaria dataset"* claims
the **combination**, not the absence of the component — and the combination is genuinely
defensible.

### C4. Related Work has no coverage of the techniques the project actually used to win

Augmentation, TTA and ensembling produced the project's best result and get no paragraph.
A short "training-time and inference-time techniques" paragraph would justify §3.2 and the
new Table 3/4 rows.

---

## D. Smaller inconsistencies worth a pass

| # | Location | Issue |
|---|---|---|
| D1 | §3.1 | "22,046 train / 5,512 validation" — actual is **22,048 / 5,510**. `results/uncertainty_results.csv` has 5,510 rows; every confusion matrix in `new things/reports/master_report.json` sums to 5,510. |
| D2 | Table 3 caption | "2,756 images per class" — actual is **2,755** per class (2,570 + 185 = 2,755). |
| D3 | Abstract / §3.5 vs `app/api.py` | The paper states T = 50 throughout. The deployed endpoint runs `mc_dropout_predict(..., n_passes=20)`. Either change the code to 50 or state the deployment trade-off explicitly. |
| D4 | Conclusion (Deployment) | "the resulting TFLite artifact is served through a FastAPI REST endpoint and a Gradio interface" — both `app/api.py` and `app/gradio_app.py` load `models/best_model.h5`, the float Keras model. The TFLite artefact is built but never served. |
| D5 | §4.1 text | "Overall accuracy on the MC-Dropout-averaged predictions is 95.01%, **marginally lower** than the 94.8% single-pass" — 95.01% is *higher* than 94.8%. Verified: MC-averaged accuracy is 95.0091%. The sentence contradicts its own numbers. |
| D6 | §3.5 / `results/triage_thresholds.json` | The committed artefact still holds `tau_low == tau_high == 0.006158545613288879`. The paper describes a minimum-separation guard producing tau_hi = 0.014034. The fix exists in the notebook but the JSON was never regenerated — regenerate it so the artefact matches the paper. |
| D7 | Introduction contribution 3 | Accurate as written (`app/gradio_app.py` does generate live Grad-CAM overlays). `app/dashboard.py` (the Dash monitoring surface, which appears in Figure 4) is unmentioned — add it or drop it from the figure. |

---

## E. Suggested Abstract rewrite

Marked-up version of the current text; only the changed clauses are called out.

> Automated malaria diagnosis from blood smear images has achieved strong classification
> performance, yet deployed models provide no measure of prediction reliability — a critical
> gap in clinical settings where a wrong decision is costly. We present a convolutional
> neural network pipeline on the NIH Malaria Cell Images dataset (27,558 images) that
> couples high-accuracy binary classification with uncertainty-aware inference and
> multi-method explainability. **[B3] We evaluate twelve model configurations under a strict
> three-way split — including a residual/squeeze-and-excitation CNN trained from scratch and
> a fully fine-tuned DenseNet121 — and report bootstrap confidence intervals and McNemar
> tests so that gains inside noise are identified as such; the best configuration, a
> weighted ensemble with test-time augmentation, reaches 96.66% accuracy and AUC 0.995 on a
> genuinely held-out test set of 5,510 images, cutting missed infections from 185 to 90
> against the baseline CNN. [B4] We further quantify the optimistic bias of the single-split
> protocol used across this literature: the same model scores 97.55% on the validation set
> it was checkpointed against and 95.75% on held-out data.** The core contribution is a
> Monte Carlo Dropout inference scheme that converts a single forward pass into a Bayesian
> approximation by retaining dropout at test time across T = 50 stochastic passes; the
> resulting predictive variance partitions predictions into three clinical triage zones —
> auto-report, second-opinion, and expert-referral — with the high-confidence zone **[A3]
> reaching 97.0% accuracy over 93.6% of cases, while the flagged 6.4% captures 43.6% of all
> model errors**. Spatial attribution from Grad-CAM, superpixel attribution from LIME, and
> pixel-level Shapley values from SHAP provide **[A2] complementary explanations that are
> compared for spatial agreement**. The quantized TFLite model achieves a 4x size reduction
> **[A1: delete the accuracy-drop clause, or measure it]**, and a REST API enables
> integration with existing laboratory workflows. Together, these components form a system
> that is not only accurate but auditable and deployable at point of care.

---

## F. Priority order (superseded by section H if CNN v2 becomes the primary model)

1. **A1, A2** — remove or substantiate. These are unsupported claims in the Abstract; they
   are the ones that cost you a paper.
2. **A4** — a wrong, checkable number in the Introduction's third paragraph.
3. **B1, B2** — the Abstract currently advertises the project's weakest result and denies
   the existence of a split the project built.
4. **A3, D5, D1, D2** — arithmetic and rounding that contradicts the paper's own tables.
5. **C1** — add the DenseNet and SE citations.
6. **B3, B4, B5, C3, C4** — reframing. Highest upside, least urgency.

---

# G. Reconsidered with Custom CNN v2 as the primary model

Re-derived from `new things/model_v2.py`, the saved layer graphs in `Models/best_model.h5`
and `new things/models/custom_cnn_v2_model.h5` (read directly with h5py), and recomputed
metrics over the frozen splits. Promoting the updated custom CNN **resolves one of the four
blocking issues, leaves two unchanged, and makes one materially worse** — plus it surfaces
four new problems that do not exist for v1.

## G1. What gets better

**The edge-deployment story survives intact.** From
`new things/reports/final_comparison.json`:

| | CNN v1 | CNN v2 |
|---|---|---|
| Params | 160,193 | 1,351,837 |
| Float weights | 0.70 MB | 5.61 MB |
| int8 | 0.18 MB | **1.41 MB** |
| Compression | 3.91x | **3.99x** |
| Single pass | 1.9 ms | 3.7 ms |
| MC-50 estimate | 109 ms | 345 ms |

The Abstract's "4x size reduction" is if anything *more* exactly true for v2 (3.99x).
1.41 MB still fits any Raspberry Pi, and 345 ms for a full 50-pass uncertainty estimate is
still negligible against clinical turnaround. **No change needed to the compression claim.**

One consequential detail: §3.5 says the 50 passes cost "~0.3s per image **on GPU**". Every
timing in this repo was measured on a **CPU-only box** (16 cores, no GPU — see
`new things/timing_benchmark.py` and `new things/README.md`). The 0.3 s figure happens to
match CNN v2's *CPU* measurement almost exactly (345 ms). Restate it as measured CPU
latency; as written it claims a GPU result the project never produced, and it understates
how good the number actually is.

## G2. What is unchanged

**A4 (WHO figures)** is model-independent. Fix as written.

**A1 (unmeasured quantization accuracy drop)** is unchanged in kind and slightly worse in
degree: for CNN v2 there is **no quantized artefact at all**.
`Models/model_quantized.tflite` (179,928 bytes) is v1's. The 1.41 MB v2 figure comes from an
in-memory `TFLiteConverter` call inside `new things/final_comparison.py` that measures
`len(buffer)` and discards it. So for v2 the paper would be claiming an accuracy drop for a
file that does not exist on disk. Same two options as A1 — measure it, or delete the clause.

**B3, B4, B5, C1-C4** are unchanged. C1 gets *more* urgent: with v2 as the primary model,
Squeeze-and-Excitation moves from a side experiment to the core architecture, and
`model_v2.py`'s own docstring already credits "Hu et al., 2018" while the bibliography does
not.

## G3. What gets worse — Grad-CAM

Three separate problems, all new to v2.

**(a) The stated feature-map size is wrong.** §3.2 says the Grad-CAM target is
"`stage4_se_scale`, 4 x 4 x 256". Tracing the graph: input 64x64, and the four
`stageN_pool` layers take it 64 -> 32 -> 16 -> 8 -> 4. `stage4_se_scale` sits **before**
`stage4_pool`, so it is **8 x 8 x 256**, not 4 x 4. (`new things/README.md` and
`CNNv2_vs_DenseNet121.md` repeat the same 4x4 error — fix all three.)

**(b) Grad-CAM resolution still halves versus v1.** `src/gradcam.py` targets a *Conv2D*
layer's output, which is taken before that block's pooling:

| | Target layer | Feature map | Pixels per heatmap cell (64x64 input) |
|---|---|---|---|
| CNN v1 | `conv_3` | **16 x 16** x 128 | 4 x 4 |
| CNN v2 | `stage4_se_scale` | **8 x 8** x 256 | 8 x 8 |

Each v2 heatmap cell covers four times the image area of a v1 cell. On a 64x64 patch where a
ring-stage parasite is a handful of pixels, that is a real loss of localisation, and §3.3
already concedes that "Grad-CAM is ... limited to the resolution of the final convolutional
feature map". Under v2 that limitation roughly doubles. Either say so explicitly, or target
`stage3_se_scale` (16 x 16 x 128) to hold v1's resolution and note the trade.

**(c) The automatic layer detection picks the wrong layer, and badly.** §3.6 states "The
last Conv2D layer is detected automatically", which `Notebooks/04_XAI.ipynb` implements as
`[l for l in model.layers if isinstance(l, Conv2D)][-1]`. In the saved v2 graph the Conv2D
layers of stage 4 appear in the order `stage4_conv_a`, `stage4_conv_b`, **`stage4_proj`** —
so auto-detection returns `stage4_proj`, the **1 x 1 projection on the residual shortcut**.
That layer carries none of the block's actual feature computation and bypasses both the
residual add and the SE attention; a Grad-CAM map built on it is close to meaningless.

`model_v2.py` anticipates the hazard and exports `LAST_CONV_LAYER = "stage4_se_scale"` as a
module constant precisely so nothing has to guess. The auto-detection sentence in §3.6 must
be replaced with the explicit constant, and the XAI notebook must be changed to match, or
every v2 Grad-CAM figure in the paper will be wrong.

## G4. What gets worse — A2 (XAI) and A3 (triage) become total gaps, not overstatements

For v1, A2 and A3 were *overclaims about work that partly exists*. For v2 they are claims
about **work that has never been run at all**.

**No XAI of any kind exists for CNN v2.** Every explainability artefact in the repo —
`reports/gradcam_results.png`, `reports/shap_vs_gradcam_comparison.png`,
`reports/uncertain_cases_gradcam.png`, `Images/cam_plots.png`, `Images/LIME.png`, and
Figure 11 — was produced from v1 (`Models/best_model.h5`, or in LIME's case
`Models/best_CNN_for_Malaria_classifier.keras`). Grad-CAM, SHAP and LIME have never been run
on `custom_cnn_v2_model.h5`.

**No MC Dropout or triage calibration exists for CNN v2 either.**
`results/uncertainty_results.csv` is 5,510 v1 rows. Table 5, the thresholds, ECE = 0.0070,
the r = 0.318 correlation, Figure 9 and Figure 10 are all v1. Worse, **the thresholds cannot
simply be carried over**, because the dropout topology differs — and MC Dropout variance is
a direct function of it:

| | CNN v1 (`best_model.h5`) | CNN v2 (`custom_cnn_v2_model.h5`) |
|---|---|---|
| Spatial dropout | 3 layers, all **p = 0.2** | 4 layers, **p = 0.2, 0.2, 0.3, 0.3** |
| Dense dropout | 2 layers, p = 0.4 | 2 layers, p = 0.4 |
| Total stochastic layers | **5** | **6** |
| Dropout before classifier | yes (`drop_5`) | yes (`drop_dense_2`) |

MC Dropout works structurally on v2 — there is a stochastic layer immediately before the
classifier, which is what matters. But the *scale* of the predictive variance will differ,
so tau_lo = 0.0061585 and tau_hi = 0.014034 are v1-calibrated constants with no meaning for
v2. Section 3.5 must be re-run end to end before the paper can state a triage protocol for
the updated CNN. This is the single largest piece of outstanding work implied by the swap,
and §5 already flags it ("Before either model replaces the current deployed CNN, its MC
Dropout and Grad-CAM behaviour ... still need to be verified end-to-end") — that sentence is
correct and should be honoured rather than quietly dropped.

## G5. Recomputed headline numbers for the updated custom CNN

Computed over the frozen splits (`new things/reports/splits.json`,
`new things/reports/tta_probs.npz`, `new things/reports/new_models_comparison.json`), 1,000
bootstrap resamples, exact binomial McNemar:

| Model | Regime | thr | Accuracy | 95% CI | AUROC | Prec | Rec | F1 | Sens | Spec | Missed | False alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN v1 | biased | 0.50 | 94.83% | [94.25, 95.41] | 0.9804 | 0.935 | 0.964 | 0.948 | 93.28% | 96.37% | 185 | 100 |
| CNN v2 (no aug) | biased | 0.50 | **95.64%** | [95.08, 96.17] | 0.9874 | 0.945 | 0.969 | 0.956 | 94.41% | 96.88% | 154 | 86 |
| CNN v2 + aug (TTA) | **clean** | 0.58 | **95.32%** | [94.74, 95.86] | 0.9871 | 0.947 | 0.960 | 0.953 | 94.63% | 96.01% | **148** | 110 |

This fills in the `–` cells that Table 3 currently leaves blank for CNN v2 (precision,
recall). Three findings follow:

1. **Both v2 variants beat v1 significantly.** McNemar, v2 no-aug vs v1: 100 wins to 55,
   **p = 0.0004**. v2 + aug vs v1: 59 to 32, **p = 0.0061**. The upgrade is real, not a
   bootstrap artefact.
2. **Augmentation did *not* significantly improve CNN v2.** 95.64% (no aug) vs 95.32%
   (aug): 70 wins to 52, **p = 0.123 — not significant**. This exactly mirrors the
   already-documented DenseNet result (p = 0.876). The honest statement is that augmentation
   changed the *operating point* — it cut missed infections from 154 to 148 while adding
   false alarms — not the accuracy.
3. **Pick the clean number.** 95.64% comes from the biased regime (that same 5,510-image set
   drove its early stopping and checkpoint selection); 95.32% is from the clean three-way
   split. Since the two are statistically indistinguishable anyway, headlining the clean
   95.32% costs nothing and removes the entire optimism objection.

**AUC 0.99 survives** for both variants (0.9874 / 0.9871), so that half of the Abstract's
claim needs no change.

**And the optimism gap now generalises across architectures** — which strengthens B4
considerably, because it is no longer a one-model curiosity:

| Model | Inner-val | Held-out test | Gap |
|---|---|---|---|
| Custom CNN v2 + aug | 96.73% | 95.32% | **+1.42 pts** |
| DenseNet121 + aug | 97.64% | 95.83% | **+1.81 pts** |

Two different architectures, same protocol, same direction, 1.4-1.8 points. That is a
publishable observation about how this benchmark is reported, and it is now demonstrable on
the paper's own primary model.

## G6. New — Table 1 and Figure 5 do not describe the model that was trained

This matters now because promoting v2 means rebuilding the architecture table, and the
existing one should not be used as a template.

Read directly from `Models/best_model.h5`, the v1 architecture is:

`conv_1(32) -> BN -> pool -> drop 0.2 | conv_2(64) -> BN -> pool -> drop 0.2 |
conv_3(128) -> BN -> pool -> drop 0.2 | GAP -> dense_1(256) -> drop 0.4 -> dense_2(128) ->
drop 0.4 -> sigmoid`

Against Table 1 and the Figure 5 caption:

| Claim in paper | Reality in `best_model.h5` |
|---|---|
| Dropout **p = 0.3** after conv blocks 1 and 2 | **p = 0.2** |
| Conv block 3 has **no** dropout | has `drop_3`, **p = 0.2** |
| Dropout(0.4) **after GAP** | **no dropout after GAP** |
| Dense(128) has **no dropout** | has `drop_5`, **p = 0.4** |
| Total **159,649** parameters | **160,193** (BatchNorm params undercounted by 544) |

Four of the five errors are about dropout placement and rate — the exact property MC Dropout
depends on — and the Figure 5 caption states the wrong version explicitly ("dropout layers
(retained at inference for MC Dropout) are placed after each of the first two convolutional
blocks (p = 0.3), after GAP, and after the first dense layer"). Rebuild both from the saved
graph, for whichever model ends up primary.

## G7. New — three different triage configurations ship in one project

Independent of which model is primary, but it undercuts every deployment claim:

| Where | tau_low | tau_high | Effect |
|---|---|---|---|
| Paper §3.5 / Table 5 | 0.0061585 | 0.014034 | the calibrated protocol |
| `results/triage_thresholds.json` (loaded by `app/gradio_app.py`) | 0.0061585 | **0.0061585** | **YELLOW zone is empty** — the artefact predates the min-separation fix |
| `src/mc_dropout.py` defaults, used by `app/api.py` | **0.015** | **0.040** | `api.py` calls `get_triage_zone(...)` without threshold arguments, so it silently uses hardcoded defaults ~2.4x and ~2.9x the calibrated values |

So the REST API the Abstract advertises does not implement the triage protocol the Abstract
describes, and the Gradio app implements a degenerate two-zone version of it. Regenerate
`results/triage_thresholds.json`, pass the thresholds explicitly in `app/api.py`, and drop
the misleading defaults from `get_triage_zone` — then the deployment claims become true.
(`app/api.py` also runs `n_passes=20`, not 50 — see D3.)

---

# H. Revised priority order for a CNN v2-primary paper

1. **G4** — run MC Dropout, recalibrate the triage thresholds, and regenerate Grad-CAM/SHAP
   for CNN v2. Without this the paper's central contribution has no v2 evidence at all, and
   Sections 3.5, 4.1, 4.2 and every figure from 8 to 11 still describe v1.
2. **G3(c)** — fix the Grad-CAM target layer before generating anything, or the new figures
   will explain a 1 x 1 shortcut projection.
3. **A1 / G2** — measure the quantized accuracy drop for v2 or delete the claim; there is
   currently not even a v2 TFLite file.
4. **A2** — implement the Grad-CAM/SHAP overlap metric, or downgrade "cross-validated" to
   "qualitatively compared", in the Abstract and contribution 2.
5. **A4** — correct the WHO figures.
6. **G5** — swap the Abstract headline to the clean 95.32% (or 95.64% clearly labelled as
   the biased regime), fill in Table 3's blank precision/recall cells, and state that
   augmentation moved the operating point rather than the accuracy (p = 0.123).
7. **G6** — rebuild Table 1 and Figure 5 from the saved graph.
8. **G3(a), G3(b), G1** — correct 4x4 to 8x8, disclose the resolution halving, relabel the
   0.3 s latency as CPU.
9. **G7** — reconcile the three triage configurations so the deployment section is true.
10. **A3, D1, D2, D5, C1** — rounding, counts, the reversed "marginally lower", and the
    DenseNet/SE citations.
11. **B3, B4, B5, C3, C4** — reframing. B4 is now stronger: the optimism gap reproduces on
    two architectures (+1.42 and +1.81 points).

---

# I. Additions and deletions needed

Content-level decisions only — what whole claims, paragraphs or threads should come out,
and what is missing. Numeric corrections are in sections A, D and G.

## I0. The one that changes the paper's argument: the ResNet50 baseline

**Delete the ResNet50 comparison as currently written. It is not just wrong, it argues
against you.**

The paper states in three places that ResNet50 beats the custom CNN:

- Table 3: `ResNet50 (TL) | 97.1% | 0.97 | 0.97 | 0.97 | 0.99 | 23.6M`
- §3.3: "attains marginally higher accuracy (97.1% vs. 94.8%) ... The 0.9-point accuracy
  gap is a deliberate trade against obtaining a usable per-image uncertainty estimate"
- §6: "The ResNet50 transfer-learning model performed slightly better, reaching 97.1%
  accuracy, but used 23.6 million parameters — approximately 148x more"

**No ResNet50 run in this project ever came close to 97.1%.** From
`reports/resnet_three_way_comparison.json`:

| Variant | Accuracy | ROC-AUC |
|---|---|---|
| 3-epoch demo, 64px, frozen | 65.88% | 0.714 |
| 30 epochs, 64px, frozen | 70.80% | 0.787 |
| 160px, `conv5_block` unfrozen | **81.34%** | 0.903 |

The best `val_accuracy` in any ResNet50 training log is 0.8328
(`scratch/train_resnet_finetune_log.txt`). `plan.md` — this project's own planning
document — states it plainly: *"every ResNet50 variant underperformed the custom CNN by
14-29 points."*

So the custom CNN does not lose to ResNet50 by 0.9 points. **It wins by 13.5.** The entire
"deliberate trade" paragraph in §3.3 apologises for a sacrifice that never happened, and
the Conclusion's "performed slightly better" is backwards.

**Delete** the 97.1% row, the trade-off framing in §3.3, and the Conclusion sentence.
**Replace** with the real result and the real reason, which `plan.md` already articulates
well: ImageNet backbones are pretrained on natural photographs at object scale, while the
diagnostic signal here is fine-grained stain texture (chromatin dots and rings) on small,
low-resolution patches; frozen or shallowly-unfrozen ImageNet features transfer poorly, and
upsampling 64px to 160px adds blur that hides the very signal being classified. That is a
substantive finding, it explains why Custom CNN v2 was built from scratch, and it is
supported by three runs and a full DenseNet121 contrast (full fine-tuning fixed it: 95.77%).

This also removes the awkwardness of the primary model being chosen for a non-accuracy
reason. It was simply the better model.

---

## I1. Deletions

### D-1. Abstract: "with less than 0.5% accuracy drop"
Never measured, and for CNN v2 there is not even a TFLite artefact on disk. Keep "4x size
reduction", delete the accuracy clause. (See A1, G2.)

### D-2. Abstract: "validated against each other" (XAI)
No agreement metric exists in the repo. Downgrade to "compared for spatial agreement" or
delete the clause. (See A2.)

### D-3. Introduction, Novelty, claim (ii)
> "cross-validate that triage protocol directly against multi-method XAI attributions,
> showing that the same images flagged as high-uncertainty are also the images for which
> Grad-CAM attribution becomes diffuse — closing the loop between 'how confident is the
> model' and 'where is the model looking.'"

This is the paper's second novelty claim and it rests on a visual impression from one
figure. Nothing measures attribution diffuseness, and nothing correlates it with sigma^2.
Either compute it (entropy or Gini of the normalised heatmap, correlated against sigma^2
across the validation set — a genuinely small job that would make this the paper's most
interesting result) or delete claim (ii) and let the novelty rest on claim (i) plus the
evaluation-protocol finding.

### D-4. Introduction, contribution 2: the word "cross-validated"
Same reason. "A multi-method XAI analysis" is defensible; "cross-validated" is not.

### D-5. Related Work: Zhu et al. [18] from the *Malaria Classification Landscape* paragraph
A 2010 active-learning paper in *IEEE Trans. Audio, Speech, and Language Processing*. Not
imaging, not medical, not malaria. Move it to the MC Dropout paragraph as generic prior art
or drop it.

### D-6. Related Work, Research Gap: the "multi-method XAI validation" leg
The gap is stated as a three-part combination the paper delivers. If D-2/D-3/D-4 are
applied, the third leg no longer describes what is delivered. Trim the gap statement to the
two legs that survive.

### D-7. Decide about LIME — probably delete it
LIME currently appears in the Abstract, contribution 2, Table 2, §3.3, §3.6, §4.2 and the
Conclusion. What backs it: **one image**, in a standalone exploratory notebook, loading a
*different* checkpoint (`Models/best_CNN_for_Malaria_classifier.keras`) from the model
every other result uses. It has **no figure in the paper**, and it is not part of the
Grad-CAM/SHAP agreement check that §3.6 describes.

It is already vestigial. Two honest options:

- **Run it properly** — same model, same 10 images as the Grad-CAM/SHAP comparison, one
  figure panel. Then every mention is earned.
- **Delete it** — the paper becomes a two-method (Grad-CAM + SHAP) explainability study,
  which is what it actually is. This is cleaner than it sounds: §3.3's justification
  paragraph still works with two methods, Table 2 loses a row, and the Abstract loses four
  words.

Do not leave it as-is. A reviewer who asks "where is the LIME result?" finds nothing.

---

## I2. Additions

### A-1. Abstract: one sentence on the model comparison
The Abstract describes a single CNN. The paper contains twelve evaluated configurations,
two architectures beyond the baseline, a three-way split, and significance testing. One
sentence covers it. (See B3, and the draft in section E.)

### A-2. Abstract: one clause on the evaluation-protocol finding
The optimism gap now reproduces on two architectures — Custom CNN v2 +1.42 points,
DenseNet121 +1.81 points. This is the most distinctive empirical result in the project and
it appears in none of the three sections. (See B4, G5.)

### A-3. Introduction: a fourth contribution
> 4. A controlled comparison of twelve model configurations under a strict three-way split,
>    with bootstrap confidence intervals and McNemar paired tests, quantifying which
>    reported gains on this benchmark are statistically real and which fall inside noise.

### A-4. Introduction: set up the two evaluation regimes before the reader reaches Table 3
Tables 3 and 4 now interleave numbers from the biased single-split regime (CNN v1, CNN v2
no-aug, DenseNet121 no-aug, all ResNet50) with numbers from the clean three-way split
(augmented models, distilled, ensemble). Nothing warns the reader. Two sentences in the
Introduction, and a `Regime` column in Table 3, fixes it. `Model_Comparision.md` §2 already
contains exactly this explanation — lift it.

### A-5. Related Work: a paragraph on training- and inference-time techniques
Augmentation, test-time augmentation, weighted ensembling and knowledge distillation
produced the project's best results and are cited nowhere. Nothing in Related Work
currently motivates §3.2's new models or the new rows in Tables 3 and 4.

### A-6. Related Work: a paragraph on evaluation protocol in this literature
The *Malaria Classification Landscape* paragraph quotes accuracies of 95-99% from six
papers with no discussion of how they were validated. Given that this project measured a
1.4-1.8 point optimism from single-split checkpoint selection, that context belongs here —
it reframes the whole accuracy race and sets up A-2. This is the strongest addition
available and costs one paragraph.

### A-7. Related Work: why ImageNet transfer underperforms on this dataset
Follows directly from I0. Currently the paper cites transfer-learning results from prior
work approvingly while its own three transfer attempts failed badly. That contrast is worth
a few sentences and it motivates the from-scratch design of CNN v2.

### A-8. Citations: DenseNet (Huang et al. 2017) and Squeeze-and-Excitation (Hu et al. 2018)
Both are central to the current Table 3/4 and to CNN v2's architecture; neither is in the
bibliography. `model_v2.py`'s own docstring already credits Hu et al. (See C1.)

---

## I3. What needs no change

- The Abstract's framing of the clinical problem and the uncertainty gap.
- The Introduction's *Relevance* and *Motivation* paragraphs — the argument that errors
  concentrate on ambiguous cases is exactly what Table 5 shows (6.42% of cases carry 43.6%
  of errors), and it is well made.
- Related Work's *Uncertainty Quantification via MC Dropout* paragraph and the
  *Explainability in Malaria Diagnosis* paragraph on Parveen et al.
- Contribution 1 and contribution 3.
- Novelty claim (i) — with the hedge in C3.

---

# J. Consolidated checklist — Abstract, Introduction, Related Work

Everything from sections A-I, scoped to the three sections and deduplicated. Work top to
bottom within each section.

## J1. Abstract

**Delete**

| | Text | Why |
|---|---|---|
| 1 | "with less than 0.5% accuracy drop" | never measured; no v2 TFLite artefact exists (A1, G2) |
| 2 | "validated against each other" | no agreement metric exists (A2) |
| 3 | "superpixel attribution from LIME" *(conditional)* | only if the LIME decision in I1/D-7 goes the delete way |

**Fix**

| | Current | Should be |
|---|---|---|
| 4 | "94.8% on the validation set, AUC 0.99" | the clean held-out number for whichever model is primary — CNN v2 + aug 95.32% / AUC 0.987, or the ensemble 96.66% / AUC 0.995 (G5) |
| 5 | "on the validation set" | "on a held-out test set" — the three-way split exists (B2) |
| 6 | "attains >= 97% accuracy" | "attains 97.0%" — measured 96.99% (A3) |
| 7 | mixed `—` / ` — ` / ` – ` | one dash style throughout; en dash for numeric ranges only |

**Add**

| | What |
|---|---|
| 8 | One sentence on the model comparison: twelve configurations, strict three-way split, bootstrap CIs and McNemar tests (B3) |
| 9 | One clause on the optimism-gap finding — reproduces on two architectures, +1.42 and +1.81 points (B4, G5) |
| 10 | Nothing else — and note items 8-9 push the abstract past the LNCS 150-250 word guidance, so compress the deployment sentence to compensate |

**Also check:** the keyword list names Grad-CAM but neither SHAP nor LIME. If the model
comparison becomes a contribution, add a keyword for it.

## J2. Introduction

**Delete**

| | Text | Why |
|---|---|---|
| 11 | Novelty claim (ii), the "same images flagged high-uncertainty are where Grad-CAM goes diffuse" loop | a visual impression from one figure; nothing measures attribution diffuseness or correlates it with sigma^2 (I1/D-3) |
| 12 | "cross-validated" in contribution 2 | same as item 2 (I1/D-4) |

**Fix**

| | Current | Should be |
|---|---|---|
| 13 | "241 million cases and 627,000 deaths in 2022 [16]" | 249 million / 608,000 for 2022 (the cited 2023 report), or 263 million / 597,000 for 2023 from the 2024 edition. The current numbers are 2020 figures from the 2021 report (A4) |
| 14 | "Figure 1 illustrates the overall organization of the proposed pipeline, from dataset preparation through uncertainty-aware inference, explainability, deployment, and evaluation" | **Figure 1 is a paper-structure diagram (section boxes), not a pipeline.** That sentence describes Figure 4. Point it at Figure 4, or rewrite it to describe a section map |
| 15 | Contribution 3, "a deployable inference stack comprising a quantized TFLite model, a REST API, and a Gradio interface" | overclaims: `app/api.py` runs T=20 not 50 and uses hardcoded uncalibrated thresholds (0.015/0.040), and `app/gradio_app.py` loads a threshold file with tau_lo == tau_hi so its YELLOW zone is empty. Fix the code or soften the claim (G7, D3) |
| 16 | Figure 1 itself | regenerate — it has no box for the CNN v2 / DenseNet121 comparison, and its Results branch has only two children |

**Add**

| | What |
|---|---|
| 17 | A fourth contribution: the controlled twelve-configuration comparison with significance testing (B3) |
| 18 | Two sentences establishing the two evaluation regimes *before* the reader reaches Table 3, which currently interleaves biased and clean numbers with no warning. `Model_Comparision.md` §2 has the text to lift (A-4) |
| 19 | A replacement for the deleted novelty claim (ii): the evaluation-protocol finding is the honest second novelty (I2/A-2) |

## J3. Related Work

**Delete**

| | Text | Why |
|---|---|---|
| 20 | Zhu et al. [18] from the *Malaria Classification Landscape* paragraph | 2010 active learning in speech/NLP; not imaging, not medical, not malaria. Move to the MC Dropout paragraph or drop (C2) |
| 21 | The "multi-method XAI validation" leg of the Research Gap statement | if items 2, 11 and 12 are applied, this leg no longer describes what the paper delivers (I1/D-6) |

**Fix**

| | Current | Should be |
|---|---|---|
| 22 | "uncertainty quantification has not yet been applied to this disease" | hedge to a combination claim: "we are not aware of prior work that calibrates MC Dropout variance into an explicit clinical triage protocol on a malaria dataset". Absence from one survey is not absence from the literature (C3) |
| 23 | the implicit framing that ImageNet transfer learning is the strong baseline | this project's three ResNet50 runs scored 65.9 / 70.8 / 81.3%. Rewrite accordingly (I0) |

**Add**

| | What |
|---|---|
| 24 | A paragraph on training- and inference-time techniques — augmentation, TTA, weighted ensembling, knowledge distillation. These produced the project's best result and are cited nowhere; nothing currently motivates §3.2 or the new rows in Tables 3 and 4 (C4) |
| 25 | A paragraph on **evaluation protocol on this benchmark** — see J4 below. This is the strongest single addition available |
| 26 | A few sentences on why ImageNet transfer underperforms on this dataset, following from item 23 (I2/A-7) |
| 27 | An explicit treatment of Mujahid et al.'s 99.8% — see J4 |
| 28 | Citations: DenseNet (Huang et al., CVPR 2017) and Squeeze-and-Excitation (Hu et al., CVPR 2018). Both are central to Tables 3-4 and to CNN v2; neither is in the bibliography (C1) |

## J4. New — the two things not previously raised

### J4a. Patient-level leakage in the split

The NIH filenames encode the source slide: `C100P61ThinF_IMG_...` is slide C100/patient P61
(healthy controls use the `C##N` form). Measured over `new things/reports/splits.json`:

| Split | Images | Distinct slide IDs | Images sharing a slide with train |
|---|---|---|---|
| train | 19,844 | 116 | — |
| inner-val | 2,204 | 115 | **1,840 (83.5%)** |
| test | 5,510 | 40 | 708 (**12.8%**) |

(About 13% of filenames use variant prefixes the pattern does not capture, so treat these as
lower bounds.)

Two consequences, and the first is good news:

**The held-out test set is largely slide-disjoint.** Only 12.8% of test images come from a
slide that also appears in training, because `flow_from_directory` with `shuffle=False`
takes the last 20% of a sorted file list, which happens to group by slide. The headline
test numbers are therefore more trustworthy than a random split would give — worth stating
explicitly, because it is a genuine methodological strength that arose by accident and a
reviewer will otherwise assume the worst.

**The inner-validation set is 83.5% leaked**, because it was carved randomly out of the
training set. That gives the +1.42 / +1.81 point optimism gap an actual mechanism: it is not
only checkpoint-selection bias, it is substantially patient-level leakage. Since inner-val
drove early stopping, threshold selection and ensemble weighting, this is worth one sentence
in the limitations and it makes the B4 finding considerably more interesting — you can name
the cause, not just measure the effect.

This belongs in Related Work (item 25) as the frame for the accuracy paragraph: results on
this benchmark are usually reported on random splits that mix cells from the same slide
across train and test, so the 95-99% range is not directly comparable across papers.

### J4b. Mujahid et al.'s 99.8% sits in Table 3 unexplained

Table 3 lists Mujahid et al. [9] at 99.8% accuracy with 0.99 across precision, recall and
F1 — roughly three points above this paper's best result — and Related Work never discusses
it. As it stands, the paper's own comparison table shows it losing to the state of the art
with no comment, which is the first thing a reviewer will notice.

Address it in Related Work, and item 25 gives the natural frame: near-ceiling figures on the
NIH set warrant scrutiny of the split protocol rather than acceptance at face value. Say
what is different — dataset variant, split construction, whether slide-level grouping was
used — or say plainly that the comparison is not like-for-like.
