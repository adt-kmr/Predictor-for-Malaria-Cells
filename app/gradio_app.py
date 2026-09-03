"""
Gradio diagnostic UI.

All of the actual inference lives in `final/serve.py`, which reads the weights, the
decision threshold and both triage thresholds out of the pipeline's own result files. This
module is only the interface: it decides what a clinician sees, not what the model does.

That split is deliberate and is the fix for how this file used to work. It previously
loaded `Models/best_model.h5` -- a model trained under the old 80/20 convention, not the
one any published number refers to -- classified at a hardcoded 0.5 cutoff, and fell back
to triage thresholds of 0.015/0.040 that were calibrated for nothing at all. Each of those
was a constant retyped here instead of read from the artifact that produced it, and none
of them was visibly wrong from inside this file. Now there is nothing to retype.

Run it (TensorFlow needs the container -- see final/Dockerfile):

    docker run --rm -p 7860:7860 -v "<repo>:/work" -w /work/app \\
        malaria-final:tf2.17.1 python gradio_app.py
"""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "final"))

import numpy as np
import gradio as gr

from serve import MalariaPredictor, available_models
import common as C

# Loading a model costs several seconds, so each one is built once on first use and kept.
_CACHE = {}

# Grad-CAM is fast enough to run on every request. LIME needs a thousand perturbed forward
# passes and SHAP a hundred gradient samples -- roughly 10 s and 7 s per image on CPU --
# so they are opt-in rather than default. That is a real deployment trade, not a
# limitation: Grad-CAM for the live read, LIME and SHAP when someone is auditing a case.
SLOW_METHODS = {"LIME (~10 s)": "lime", "SHAP (~7 s)": "shap"}

ZONE_BADGE = {"GREEN": "🟩 GREEN", "YELLOW": "🟨 YELLOW", "RED": "🟥 RED",
              "UNCALIBRATED": "⬜ UNCALIBRATED"}


def get_predictor(key):
    if key not in _CACHE:
        _CACHE[key] = MalariaPredictor(key)
        print("\n[loaded] %s\n%s\n" % (key, _CACHE[key].describe()), flush=True)
    return _CACHE[key]


def analyse(image, model_key, extra_methods):
    if image is None:
        return ("—", "—", "—", "—", None, None, None, "Upload a cell image to begin.")

    p = get_predictor(model_key)
    r = p.predict(image)

    methods = ["gradcam"] + [SLOW_METHODS[m] for m in (extra_methods or [])]
    e = p.explain(image, methods=methods,
                  predicted_class=(C.UNINFECTED if not r["parasitized"] else C.PARASITIZED))

    label = ("⚠️ PARASITIZED" if r["parasitized"] else "✅ UNINFECTED")
    conf = "%.1f%%" % r["confidence_percent"]
    # The raw variance is shown alongside the zone because the zone is a threshold applied
    # to it, and a reader who wants to second-guess the boundary needs the number.
    uncert = "%s  (sigma^2 = %.2e over %d passes)" % (
        r["uncertainty_level"], r["uncertainty_sigma2"], r["mc_passes"])
    triage = "%s — %s" % (ZONE_BADGE.get(r["triage_zone"], r["triage_zone"]),
                          r["triage_action"])

    notes = [
        "**Model** `%s` · decision threshold **%.3f** (%s) · %s"
        % (r["model"], r["decision_threshold"], r["threshold_source"],
           "4-view TTA" if r["tta"] else "single view"),
        "**P(uninfected)** %.4f · **P(parasitized)** %.4f · %d ms"
        % (r["probability_uninfected"], r["probability_parasitized"], r["latency_ms"]),
    ]
    if r["tau_low"] is not None:
        notes.append("**Triage cuts** tau_low = %.3g, tau_high = %.3g, calibrated on the "
                     "inner-validation split." % (r["tau_low"], r["tau_high"]))
    if "agreement" in e:
        bits = ["%s **%.3f**" % (k.replace("_vs_", " vs "), v["iou"])
                for k, v in e["agreement"].items()]
        notes.append("**Cross-method agreement (IoU)** " + " · ".join(bits)
                     + " — random overlap would be %.3f."
                     % e["agreement_random_baseline"])
    if e["timings_ms"]:
        notes.append("**Explanation cost** " + ", ".join(
            "%s %.0f ms" % (k, v) for k, v in e["timings_ms"].items()))

    return (label, conf, uncert, triage,
            e.get("gradcam"), e.get("lime"), e.get("shap"), "\n\n".join(notes))


DESCRIPTION = """
# Malaria Diagnostic Support System

Upload a segmented blood-smear cell. The system returns a classification, an **epistemic
uncertainty** estimate from Monte Carlo Dropout, a triage recommendation, and attribution
maps showing which pixels drove the decision.

**The uncertainty is the point.** A sigmoid score near 0 or 1 is not confidence — the
network reports it on easy and hard cells alike. Running the image through 50 stochastic
sub-networks and measuring how much they disagree gives a signal that does track error: on
the held-out test set, the most-certain 10% of cells are classified with 100% accuracy and
the least-certain 10% with 69%.

### Triage zones
| Zone | Meaning | Held-out test behaviour (DenseNet121) |
|---|---|---|
| 🟩 **GREEN** | Auto-reportable | 88.2% of cells, 98.8% accuracy |
| 🟨 **YELLOW** | Second opinion | 7.3% of cells, 80.5% accuracy |
| 🟥 **RED** | Expert microscopy | 4.5% of cells, 57.9% accuracy |

Routing the flagged 11.8% to a human catches **75.9% of all the model's errors**.
"""


def build():
    models = available_models()
    if not models:
        raise SystemExit("no models in final/models — run final/step1_collect_models.py")
    default = "densenet121" if "densenet121" in models else models[0]

    with gr.Blocks(title="Malaria Diagnostic AI") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="numpy", label="Cell image")
                model_key = gr.Dropdown(models, value=default, label="Model")
                extras = gr.CheckboxGroup(
                    list(SLOW_METHODS), value=[],
                    label="Additional explanations (slower)",
                    info="Grad-CAM always runs. LIME and SHAP are model-agnostic "
                         "cross-checks — useful when auditing a specific case.")
                go = gr.Button("Analyse", variant="primary")
            with gr.Column(scale=1):
                out_label = gr.Textbox(label="Prediction")
                out_conf = gr.Textbox(label="Confidence")
                out_uncert = gr.Textbox(label="Epistemic uncertainty")
                out_triage = gr.Textbox(label="Triage recommendation")
        with gr.Row():
            out_gc = gr.Image(label="Grad-CAM", type="numpy")
            out_lime = gr.Image(label="LIME", type="numpy")
            out_shap = gr.Image(label="SHAP", type="numpy")
        out_notes = gr.Markdown()

        outputs = [out_label, out_conf, out_uncert, out_triage,
                   out_gc, out_lime, out_shap, out_notes]
        go.click(analyse, [image, model_key, extras], outputs)
        image.change(analyse, [image, model_key, extras], outputs)
    return demo


if __name__ == "__main__":
    print("available models: %s" % ", ".join(available_models()))
    build().launch(server_name="0.0.0.0", server_port=7860)
