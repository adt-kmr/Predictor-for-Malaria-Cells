"""
FastAPI service exposing the diagnostic pipeline as a REST endpoint.

Inference comes from `final/serve.py`, which reads the weights, decision threshold and
triage thresholds out of the pipeline's own result files, so what this endpoint returns is
what the paper reports. That was not previously true here: this service ran **T = 20**
MC Dropout passes while every published threshold was calibrated at T = 50. Fewer passes
give a noisier variance estimate on a different scale, so the endpoint was applying
thresholds fitted for a measurement it was not making, and no error would ever have
surfaced — the numbers simply meant something else. It also classified at a fixed 0.5
cutoff, which for DenseNet121 is 199 missed infections on the test set against 104 at that
model's own operating point.

Endpoints:
    GET  /                 service description
    GET  /health           liveness plus what is loaded
    GET  /models           models available, and the configuration each is served under
    POST /predict          classification, uncertainty, triage        (~0.7 s)
    POST /explain          the above plus attribution maps as PNG     (~1 s to ~18 s)

Run it (TensorFlow needs the container -- see final/Dockerfile):

    docker run --rm -p 8000:8000 -v "<repo>:/work" -w /work/app \\
        malaria-final:tf2.17.1 python api.py
"""
import base64
import io
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "final"))

import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import JSONResponse

from serve import MalariaPredictor, available_models, DEFAULT_MODEL
import common as C

app = FastAPI(
    title="Malaria Detection API",
    description="Uncertainty-aware malaria cell classification with multi-method XAI.",
    version="2.0-clean-split",
)

_CACHE = {}


def get_predictor(key):
    """Load on first use and keep. Model construction costs seconds; requests should not."""
    if key not in _CACHE:
        if key not in available_models():
            raise KeyError(key)
        _CACHE[key] = MalariaPredictor(key)
        print("\n[loaded] %s\n%s\n" % (key, _CACHE[key].describe()), flush=True)
    return _CACHE[key]


def read_image(contents):
    """Decode an uploaded file to an RGB uint8 array.

    cv2.imdecode returns BGR; every model here was trained on RGB, and feeding the two
    channels swapped is the kind of error that degrades accuracy without raising anything.
    """
    import cv2
    arr = np.frombuffer(contents, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not decode the uploaded file as an image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def png_b64(rgb):
    """Encode an overlay as a base64 PNG so it can travel in the JSON body."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.uint8(rgb)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
async def root():
    return {
        "service": "Malaria Detection API",
        "version": app.version,
        "docs": "/docs",
        "models": available_models(),
        "note": ("thresholds, weights and triage cuts are read from final/reports/*.json, "
                 "so this service and the paper cannot disagree"),
    }


@app.get("/health")
async def health():
    return {"status": "healthy",
            "models_available": available_models(),
            "models_loaded": sorted(_CACHE)}


@app.get("/models")
async def models():
    """What each model would be served under, without loading it."""
    out = {}
    try:
        ev = C.load_json("evaluation.json")
        mc = C.load_json("mc_dropout.json")
    except FileNotFoundError:
        ev, mc = {"models": {}}, {"models": {}}
    for key in available_models():
        spec = C.MODEL_REGISTRY[key]
        row = {"label": spec["label"], "input_px": spec["img_size"],
               "preprocessing": spec["prep"]}
        e = ev.get("models", {}).get(key)
        if e:
            op = e["operating_points"]["clinical"]
            row["decision_threshold"] = op["threshold"]
            row["operating_point"] = "clinical (%s)" % op["how"]
            row["test_accuracy"] = op["test"]["accuracy"]
            row["test_missed_infections"] = op["test"]["missed_infections"]
        m = mc.get("models", {}).get(key)
        if m:
            row["tau_low"] = m["thresholds"]["tau_low"]
            row["tau_high"] = m["thresholds"]["tau_high"]
            row["mc_passes"] = mc["T"]
            row["error_enrichment"] = m["test_zones"]["_flagged_total"]["error_enrichment"]
        out[key] = row
    return out


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  model: str = Query(DEFAULT_MODEL, description="model key")):
    try:
        predictor = get_predictor(model)
    except KeyError:
        return JSONResponse({"error": "unknown model %r" % model,
                             "available": available_models()}, status_code=400)
    try:
        image = read_image(await file.read())
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    r = predictor.predict(image)
    r["filename"] = file.filename
    return JSONResponse(r)


@app.post("/explain")
async def explain(file: UploadFile = File(...),
                  model: str = Query(DEFAULT_MODEL, description="model key"),
                  methods: str = Query("gradcam",
                                       description="comma-separated: gradcam, lime, shap")):
    """Prediction plus attribution overlays.

    `methods` is a parameter rather than a fixed set because the three differ by an order
    of magnitude in cost: Grad-CAM is about a second, SHAP seven, LIME ten. A live read
    wants Grad-CAM; an audit of a disputed case wants all three, and the cross-method
    agreement that comes with them.
    """
    try:
        predictor = get_predictor(model)
    except KeyError:
        return JSONResponse({"error": "unknown model %r" % model,
                             "available": available_models()}, status_code=400)

    wanted = [m.strip().lower() for m in methods.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in ("gradcam", "lime", "shap")]
    if unknown:
        return JSONResponse({"error": "unknown method(s) %s" % unknown,
                             "available": ["gradcam", "lime", "shap"]}, status_code=400)
    try:
        image = read_image(await file.read())
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    r = predictor.predict(image)
    e = predictor.explain(
        image, methods=wanted,
        predicted_class=(C.PARASITIZED if r["parasitized"] else C.UNINFECTED))

    r["filename"] = file.filename
    r["explanations"] = {m: png_b64(e[m]) for m in wanted if m in e}
    r["explanation_timings_ms"] = e["timings_ms"]
    r["explained_class"] = e["predicted_class"]
    if "agreement" in e:
        r["cross_method_agreement"] = {
            k: {"iou": v["iou"], "spearman": v["spearman"]}
            for k, v in e["agreement"].items()}
        r["agreement_random_baseline"] = e["agreement_random_baseline"]
    return JSONResponse(r)


if __name__ == "__main__":
    import uvicorn
    print("available models: %s" % ", ".join(available_models()))
    uvicorn.run(app, host="0.0.0.0", port=8000)
