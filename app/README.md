# `app/` — serving the pipeline

Two front ends over the same inference path. Neither contains any model logic: both import
`final/serve.py`, which reads the weights, the decision threshold and both triage
thresholds out of `final/reports/*.json`. Rerunning the pipeline updates what is served;
there is nothing to copy across by hand.

| File | What it is |
|---|---|
| `gradio_app.py` | Clinician-facing UI. Prediction, uncertainty, triage zone, and Grad-CAM / LIME / SHAP overlays. |
| `api.py` | REST service for integration with a LIMS. |
| `dashboard.py` | Dash monitoring surface (unchanged, plots only). |

Everything runs in the pipeline's own container, because TensorFlow cannot run on this
host — Windows Smart App Control blocks its unsigned extension modules — and because
serving from a different environment than the one that produced the results is exactly how
the two drifted apart before.

## Run

```powershell
# build once (from the repo root)
cd final; .\run.ps1 -BuildOnly; cd ..

# Gradio UI  ->  http://localhost:7860
docker run --rm -p 7860:7860 -v "${PWD}:/work" -w /work/app malaria-final:tf2.17.1 python gradio_app.py

# REST API   ->  http://localhost:8000/docs
docker run --rm -p 8000:8000 -v "${PWD}:/work" -w /work/app malaria-final:tf2.17.1 python api.py
```

## API

```
GET  /              service description and available models
GET  /health        liveness, plus which models are loaded
GET  /models        every model's decision threshold, triage cuts and held-out test scores
POST /predict       classification + uncertainty + triage                      (~0.7 s)
POST /explain       the above plus attribution overlays as base64 PNG   (~1 s to ~18 s)
```

```bash
curl -X POST "http://localhost:8000/predict?model=densenet121" -F "file=@cell.png"
curl -X POST "http://localhost:8000/explain?model=densenet121&methods=gradcam,lime,shap" -F "file=@cell.png"
```

`/predict` returns the label, `P(uninfected)`, the confidence measured against that
model's own threshold, sigma^2 over 50 MC Dropout passes, the triage zone and the action.
`/explain` adds one PNG per requested method plus the cross-method IoU agreement, in the
same units the paper reports.

## What each request actually does

1. Resize and preprocess to the model's own convention (64 px + rescale for the custom
   CNNs, 96 px + `densenet.preprocess_input` for DenseNet121). Getting this wrong is silent
   — the model still returns a number, just a much worse one.
2. **50 MC Dropout passes** with BatchNorm pinned to inference mode. Mean is the
   prediction, variance is the epistemic uncertainty. For DenseNet121 the deterministic
   backbone runs once and only the stochastic head is replayed, which is exact and about
   35x faster than replaying the whole network.
3. **4-view test-time augmentation** for the reported probability, because that is what the
   decision threshold was fitted against.
4. Compare against **that model's** decision threshold, not 0.5.
5. Map sigma^2 onto **that model's** calibrated GREEN / YELLOW / RED cuts.
6. On `/explain`, attribute with the requested methods — all explaining the *predicted*
   class, so a warm region always means "evidence for what this model decided".

## Cost

| Step | DenseNet121, CPU |
|---|---:|
| `/predict` (50 MC passes + 4-view TTA) | ~0.7 s |
| Grad-CAM | ~0.6 s |
| SHAP | ~6 s |
| LIME | ~10 s |

Grad-CAM is cheap enough to return on every request; LIME and SHAP are opt-in. That is a
deployment position worth stating rather than hiding: Grad-CAM for the live read, LIME and
SHAP when someone is auditing a specific case and wants two independent methods to
corroborate it.

## What changed, and why it mattered

This folder previously ran a different model with different constants from the paper, and
nothing about it looked wrong from the inside:

| | Before | Now |
|---|---|---|
| Weights | `Models/best_model.h5`, trained under the old 80/20 convention where the reported split also drove early stopping | the clean-split models the paper reports |
| Decision threshold | fixed 0.5 | each model's own inner-validation operating point (0.771 for DenseNet121) |
| MC passes | 50 in the UI, **20** in the API | 50 everywhere, matching what the thresholds were calibrated at |
| Triage cuts | `results/triage_thresholds.json` held `tau_low == tau_high`, so **YELLOW was empty**; the fallback was 0.015/0.040, matching no model | read per model from the calibration |
| Explanations | Grad-CAM only | Grad-CAM, LIME and SHAP, with cross-method agreement |

Every one of those was a constant retyped in the serving code instead of read from the
artifact that produced it. `src/mc_dropout.py` and `src/gradcam.py` still exist for the
notebooks, and `src/mc_dropout.py` now carries a header explaining why its defaults should
not be used for serving.
