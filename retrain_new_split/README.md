# Retraining on the 72/8/20 split

Retrains the earlier models of this project on the **three-way split** that the augmented
CNN v2 and DenseNet121 runs used, so that their numbers stop being optimistically biased
and become directly comparable to the clean-eval rows in [`../new things/RESULTS.md`](../new%20things/RESULTS.md).

| | Status |
|---|---|
| Custom CNN v1 | **done** — 94.94% on held-out test, see [Results](#results) |
| ResNet50 | deferred, not in scope for this pass |

## The problem this fixes

Every pre-augmentation experiment in this repo trained on 80% of `cell_images/` and then
used the *same* held-out 20% for three different jobs: early stopping, checkpoint
selection, and final reporting. A checkpoint chosen by peeking at the reported set is
optimistically biased, which is why `RESULTS.md` marks those rows **"clean eval? no"**:

| Model | Accuracy | Clean eval? |
|---|---|---|
| Custom CNN v1 (baseline) | 94.83% | no |
| Custom CNN v1 retrained | 94.85% | no |
| CNN v2 + aug + TTA | 95.26% | **yes** |
| DenseNet + aug + TTA | 95.99% | **yes** |

Comparing a biased 94.83% against an unbiased 95.26% understates the real gap by an
unknown amount. The size of the effect is not hypothetical — the augmented DenseNet121
scored 97.55% on inner-val but 95.64% on held-out test, a **1.9-point drop from
checkpoint-selection bias alone**.

## The split

Loaded from `../new things/reports/splits.json`, unchanged:

| Split | Images | Share | Role |
|---|---|---|---|
| `train` | 19,844 | 72% | gradient updates only |
| `inner_val` | 2,204 | 8% | early stopping, checkpoint selection, threshold tuning |
| `test` | 5,510 | 20% | scored once, at the end |

Perfectly class-balanced at every level (9,922 / 1,102 / 2,755 per class), zero overlap
between splits, all 27,558 files verified present.

The test set is **byte-for-byte the original 20% validation split** — the same 5,510
images every model in this project has ever been scored on. That is what makes the new
CNN v1 number comparable to the old one: the evaluation set does not change, only what
the model was allowed to see while training.

The split is **read, never regenerated**. A different Keras version could order
`flow_from_directory` differently, and a model scored on a slightly different 5,510
images would silently stop being comparable to the rows it exists to be compared with.
`splits_loader.py` asserts the counts and re-checks for leakage on every load.

## What is held constant

Only the split changes. `train_cnn_v1.py` imports `build_custom_cnn` from
[`../src/model.py`](../src/model.py) rather than copying it, so the architecture cannot
drift, and keeps the original `rescale=1./255`, no augmentation, 64×64, batch 32, the
`[1e-3, 1e-4, 1e-5]` learning-rate search, Adam, `EarlyStopping(patience=5)`,
`ModelCheckpoint(save_best_only=True)` and `ReduceLROnPlateau(factor=0.5, patience=3)`.

Two deviations, both documented in the script's docstring:

1. **Epoch cap 8 → 40.** The original notebook's cap carried the comment *"Limit steps so
   tests finish reasonably fast in this simulation. Replace with full for real run."*
   40 epochs at patience 5 is the budget `train_custom_cnn_v2.py` used, so v1 and v2 get
   equal opportunity to converge.
2. **The learning rate is selected by lowest `val_loss`** instead of being hardcoded to
   `1e-3` after printing the search table. With balanced classes and two probe epochs,
   `val_accuracy` ties are common and loss is the finer signal.

## Running it

TensorFlow **cannot run natively on this machine**: Windows Smart App Control blocks its
unsigned extension modules (`CodeIntegrity` event 3077 on `_pywrap_python_op_gen.pyd`,
policy state `1` = enforcing). The policy covers Windows binaries only, so the same
TensorFlow build works as Linux code in a container.

```powershell
# Docker Desktop must be running.
.\run_in_docker.ps1                              # train, then evaluate
.\run_in_docker.ps1 -ReuseLrSearch               # skip the ~13 min LR probe
.\run_in_docker.ps1 -Script splits_loader.py     # ~10s sanity check
.\run_in_docker.ps1 -Script evaluate_cnn_v1.py   # re-score an existing checkpoint
```

The repo mounts at `/work`, so `cell_images/`, `src/` and the split JSON resolve exactly
as they do on the host. Output is tee'd to `reports/<script>_log.txt` **inside the
container**. That last detail is not cosmetic: Windows PowerShell 5.1 wraps every stderr
line from a native executable in a `NativeCommandError`, so piping `docker run ... 2>&1`
through `Tee-Object` turns TensorFlow's first startup warning into a terminating error —
and kills only the client, leaving the container training into a void.

`-ReuseLrSearch` reuses a previous run's learning-rate search instead of re-probing for
~13 minutes. It is **opt-in**, and the script still refuses the cache unless `img_size`,
`batch_size`, `seed`, `search_epochs`, `augmentation`, `architecture_source`, the sample
counts and the LR grid all match. The history JSON records `lr_search_reused` either way.

Measured on 16 CPU cores: **~130 s/epoch**, LR search 13.5 min, full training 38.6 min
(18 epochs before early stopping), evaluation ~1 min.

If you would rather run it natively, the alternative is turning Smart App Control off in
Windows Security → App & browser control. Note that on Windows 11 this is **one-way**:
re-enabling it requires reinstalling the OS.

## Output

| File | Contents |
|---|---|
| `models/cnn_v1_new_split.keras` | best checkpoint, selected on `inner_val` |
| `models/cnn_v1_new_split.h5` | same weights as legacy HDF5, for parity with `Models/` |
| `reports/cnn_v1_new_split_history.json` | LR search, full history, timings, best epoch |
| `reports/cnn_v1_new_split_history.csv` | per-epoch metrics |
| `reports/cnn_v1_new_split_results.json` | held-out test metrics, CIs, McNemar |
| `reports/cnn_v1_new_split_probs.npz` | raw probabilities on `inner_val` + `test` |

`evaluate_cnn_v1.py` reports the test set at three cutoffs — 0.5, the `inner_val`
accuracy-optimal threshold, and the `inner_val` 98%-sensitivity threshold. Tuning a
threshold is legitimate here for the first time: for the old CNN v1 it would have had to
be fitted on the test set itself, which is why `final_report.py` refused to quote one.

It also runs a **McNemar paired test** against the old biased CNN v1 predictions on the
identical 5,510 images. Metric definitions, the bootstrap CI procedure and the McNemar
implementation are taken from [`../new things/final_report.py`](../new%20things/final_report.py)
so the rows drop straight into that table.

## Results

Training early-stopped at epoch 18 with best weights from **epoch 13** (38.6 min, 160,193
params, `lr=1e-3` selected by the search — the same value the original notebook
hardcoded). `ReduceLROnPlateau` fired at epochs 10 and 16. Best `inner_val`: loss 0.1037,
accuracy 96.60%.

Held-out test, 5,510 images, thresholds fitted on `inner_val` only:

| Cutoff | thr | Accuracy | AUROC | Sens | Spec | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| default | 0.500 | **94.94%** | 0.9854 | 92.78% | 97.10% | 199 | 80 |
| `inner_val` accuracy-tuned | 0.570 | 94.94% | 0.9854 | 93.14% | 96.73% | 189 | 90 |
| `inner_val` 98% sensitivity | 0.885 | 92.43% | 0.9854 | 96.19% | 88.68% | 105 | 312 |

Accuracy 95% CI **94.39%–95.54%**, AUROC 95% CI **0.9827–0.9880** (1,000 bootstrap
resamples).

### The selection bias was not detectable

| Model | Eval | Accuracy | AUROC | Missed | False alarms |
|---|---|---|---|---|---|
| CNN v1 baseline (80/20) | biased | 94.83% | 0.9804 | 185 | 100 |
| CNN v1 retrained (80/20) | biased | 94.85% | 0.9865 | 189 | 95 |
| CNN v1 (72/8/20, this run) | **clean** | **94.94%** | 0.9854 | 199 | 80 |

McNemar on the identical images: **+0.11 pts (p=0.58)** and **+0.09 pts (p=0.66)**. Both
well inside the ±0.55-point confidence interval, so the honest reading is *no measurable
difference*.

This contradicts the expectation this folder was built on. The bias is real and large for
DenseNet121 — 1.9 points between inner-val and clean test — but for CNN v1 it is
invisible. The likely reason is capacity: at 160K heavily-dropout-regularised parameters
CNN v1 plateaus rather than overfits, so choosing a checkpoint by peeking at the reported
set has almost nothing to choose between. DenseNet121, at ~7M parameters, reached 99.4%
train against 95.3% val and had plenty to exploit.

Two things are worth noting anyway. The clean run reached this on **10% less training
data** (19,844 vs 22,048 images) and improved AUROC over the baseline (0.9854 vs 0.9804).
And the mechanism is still visible within this run itself: it scores **96.60% on the
`inner_val` it selected against versus 94.94% on held-out test — a 1.66-point gap**. That
is exactly the inflation the old protocol would have absorbed into its headline number;
CNN v1 simply did not have the capacity to convert it into a better-looking checkpoint.

**Practical consequence:** the `RESULTS.md` row for CNN v1 can be marked clean-eval at
94.94% rather than being treated as suspect. The comparisons against CNN v2 and
DenseNet121 in that table were not being distorted by CNN v1's side of the ledger.

## Label convention

Inherited from `flow_from_directory` and pinned explicitly via `classes=CLASS_NAMES`:
**Parasitized = 0, Uninfected = 1**. So a *missed infection* is a true-0 predicted as 1,
and *sensitivity* is recall on class 0. `train_cnn_v1.py` asserts this mapping at startup
— getting it backwards would invert every clinical number in the report.
