"""
One inference path, shared by the Gradio UI, the REST API and anything else that serves a
prediction. This is the module the deployment code imports.

It exists because the serving code and the paper had drifted apart, in ways that were
invisible from either side:

  * the app loaded `Models/best_model.h5`, trained under the old 80/20 convention where
    the reported split also drove early stopping -- not the clean-split model any number
    in the paper refers to;
  * the REST endpoint ran T=20 MC Dropout passes while the paper says 50 throughout, so
    it produced a sigma^2 on a different scale from the one the thresholds were fitted for;
  * `results/triage_thresholds.json` holds tau_low == tau_high == 0.00616, which makes the
    YELLOW zone mathematically empty -- the three-zone protocol was serving two zones;
  * the fallback thresholds hardcoded in the app (0.015 / 0.040) match no model in the
    comparison, and were applied to whichever model happened to be loaded even though the
    calibrated values differ between models by more than an order of magnitude
    (DenseNet121's tau_low is 3.6e-4, CNN v1's is 5.1e-3);
  * the decision threshold was fixed at 0.5, though DenseNet121's own operating point is
    0.52 and its accuracy peaks near 0.80 -- at 0.5 it misses 199 infections, at 0.80 it
    misses 104;
  * and only Grad-CAM was wired up, so LIME and SHAP existed in the analysis but never
    reached anyone using the system.

Every one of those is a case of a constant being retyped somewhere instead of being read
from the artifact that produced it. So this module reads all of them -- the weights, the
decision threshold, both triage thresholds -- out of `final/reports/*.json`, keyed by which
model is being served. Rerunning the pipeline updates the deployment; there is nothing to
copy across by hand.

Usage:

    from serve import MalariaPredictor
    p = MalariaPredictor("densenet121")
    result = p.predict(rgb_uint8_image)          # prediction + uncertainty + triage
    overlays = p.explain(rgb_uint8_image)        # {'gradcam': img, 'lime': img, 'shap': img}
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import common as C
import step3_mcdropout as MC
import step4_xai as XAI

DEFAULT_MODEL = "densenet121"

# Which operating point the served decision threshold comes from. "clinical" is the
# sensitivity-targeted point rather than the accuracy-optimal one, because a screening
# deployment is exactly the setting where trading specificity for sensitivity is the
# intent -- the accuracy-tuned threshold is the right choice for comparing models on
# paper and the wrong one for deciding whether a patient gets a second look.
DEFAULT_OPERATING_POINT = "clinical"


class MalariaPredictor:
    """Serve one model with the uncertainty and explanations the paper describes."""

    def __init__(self, model_key=DEFAULT_MODEL, t_passes=None,
                 operating_point=DEFAULT_OPERATING_POINT, use_tta=True, warm=True):
        if model_key not in C.MODEL_REGISTRY:
            raise ValueError("unknown model %r; choose from %s"
                             % (model_key, list(C.MODEL_REGISTRY)))
        self.key = model_key
        self.spec = C.MODEL_REGISTRY[model_key]
        self.img_size = self.spec["img_size"]
        self.prep = C.preprocess_fn(self.spec["prep"])
        self.use_tta = use_tta
        self.operating_point = operating_point

        C.configure_threads()
        self.model = C.load_model(model_key)
        self._grad_model = XAI.make_gradcam_model(self.model, self.spec["gradcam_layer"])

        # --- decision threshold, read from the evaluation the paper reports -------------
        self.decision_threshold = 0.5
        self.threshold_source = "default 0.5 (no evaluation.json found)"
        try:
            ev = C.load_json("evaluation.json")
            point = ev["models"][model_key]["operating_points"][operating_point]
            self.decision_threshold = float(point["threshold"])
            self.threshold_source = "%s operating point, fitted on inner_val" % operating_point
        except (FileNotFoundError, KeyError):
            pass

        # --- triage thresholds, read from the MC Dropout calibration --------------------
        self.tau_low = self.tau_high = None
        self.t_passes = t_passes or MC.T_PASSES
        self.triage_source = "not calibrated"
        try:
            mcj = C.load_json("mc_dropout.json")
            entry = mcj["models"][model_key]
            self.tau_low = float(entry["thresholds"]["tau_low"])
            self.tau_high = float(entry["thresholds"]["tau_high"])
            # T must match what the thresholds were fitted at: sigma^2 from 20 passes is a
            # noisier estimate on a different scale than sigma^2 from 50, and a threshold
            # calibrated for one does not transfer to the other.
            self.t_passes = t_passes or int(mcj["T"])
            self.triage_source = mcj["zone_scheme"]
            self.zone_reference = {
                z: entry["test_zones"][z] for z in ("GREEN", "YELLOW", "RED")}
        except (FileNotFoundError, KeyError):
            self.zone_reference = {}

        # --- MC Dropout machinery ------------------------------------------------------
        import tensorflow as tf
        self._tf = tf
        self._n_bn = 0
        for layer in self.model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                # Inference mode, so sigma^2 reflects Dropout sampling and not which other
                # images happen to share the batch.
                layer.trainable = False
                self._n_bn += 1
        self._n_drop = sum(1 for l in self.model.layers
                           if isinstance(l, tf.keras.layers.Dropout))
        if self._n_drop == 0:
            raise ValueError("%s has no Dropout layers; MC Dropout is undefined for it"
                             % model_key)

        split = MC.split_at_first_dropout(self.model)
        self._trunk = self._tail = None
        if split is not None:
            trunk, tail = split
            probe = np.zeros((1, self.img_size, self.img_size, 3), dtype=np.float32)
            direct = np.asarray(self.model(probe, training=False)).reshape(-1)
            via = np.asarray(tail(trunk(probe, training=False), training=False)).reshape(-1)
            if np.allclose(direct, via, atol=1e-5):
                self._trunk, self._tail = trunk, tail

        self._background = None
        if warm:
            self._warm_up()

    # ---------------------------------------------------------------------------------
    def _warm_up(self):
        """Trace the graphs once so the first real request is not the slow one."""
        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.predict(blank)

    def _prepare(self, image):
        """Accept any HxWx3 uint8 RGB image; return (display_rgb, model_input_batch)."""
        import cv2
        img = np.asarray(image)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        if img.shape[-1] == 4:
            img = img[..., :3]
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        resized = cv2.resize(img, (self.img_size, self.img_size),
                             interpolation=cv2.INTER_AREA)
        raw = resized.astype(np.float32)
        return resized, self.prep(raw.copy())[None, ...]

    def _mc_passes(self, x):
        """(T,) probabilities for one image, Dropout sampled, BatchNorm pinned."""
        tf = self._tf
        xt = tf.convert_to_tensor(x, tf.float32)
        if self._trunk is not None:
            # The backbone is deterministic, so it runs once and only the stochastic head
            # is replayed -- exactly the restructuring step3 verifies numerically.
            feat = self._trunk(xt, training=False)
            return np.array([float(np.asarray(self._tail(feat, training=True)).reshape(-1)[0])
                             for _ in range(self.t_passes)])
        return np.array([float(np.asarray(self.model(xt, training=True)).reshape(-1)[0])
                         for _ in range(self.t_passes)])

    def _tta_probability(self, display_rgb):
        """Single-pass probability averaged over the 4 dihedral views."""
        raw = display_rgb.astype(np.float32)
        batch = np.stack([self.prep(fn(raw).copy()) for fn in C.TTA_VIEWS.values()])
        return float(self.model.predict(batch, verbose=0).reshape(-1).mean())

    # ---------------------------------------------------------------------------------
    def triage(self, sigma2):
        """Map an uncertainty value onto the calibrated three-zone protocol."""
        if self.tau_low is None:
            return {"zone": "UNCALIBRATED", "action": "no calibrated thresholds available",
                    "level": "UNKNOWN"}
        if sigma2 < self.tau_low:
            return {"zone": "GREEN", "level": "LOW",
                    "action": "High confidence — auto-report"}
        if sigma2 < self.tau_high:
            return {"zone": "YELLOW", "level": "MEDIUM",
                    "action": "Borderline — second opinion recommended"}
        return {"zone": "RED", "level": "HIGH",
                "action": "High uncertainty — refer for expert microscopy"}

    def predict(self, image):
        """Full prediction: label, calibrated probability, uncertainty and triage zone."""
        t0 = time.time()
        display, x = self._prepare(image)

        passes = self._mc_passes(x)
        mean = float(passes.mean())
        sigma2 = float(passes.var())

        # The reported probability is the TTA average when TTA is on, because that is what
        # the decision threshold was fitted against in step2.
        prob_uninfected = self._tta_probability(display) if self.use_tta else mean
        is_uninfected = prob_uninfected >= self.decision_threshold
        label = C.CLASS_NAMES[C.UNINFECTED if is_uninfected else C.PARASITIZED]

        # Confidence is distance from this model's own threshold, rescaled to [50, 100].
        # Using 0.5 here would misreport a model whose operating point is 0.78.
        thr = self.decision_threshold
        span = (1.0 - thr) if is_uninfected else thr
        margin = abs(prob_uninfected - thr) / span if span > 0 else 0.0
        confidence = 50.0 + 50.0 * min(max(margin, 0.0), 1.0)

        zone = self.triage(sigma2)
        return {
            "model": self.key,
            "label": label,
            "parasitized": not is_uninfected,
            "probability_uninfected": prob_uninfected,
            "probability_parasitized": 1.0 - prob_uninfected,
            "confidence_percent": confidence,
            "decision_threshold": thr,
            "threshold_source": self.threshold_source,
            "mc_mean": mean,
            "uncertainty_sigma2": sigma2,
            "mc_passes": self.t_passes,
            "mc_pass_std": float(passes.std()),
            "triage_zone": zone["zone"],
            "triage_action": zone["action"],
            "uncertainty_level": zone["level"],
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "tta": self.use_tta,
            "latency_ms": round(1000 * (time.time() - t0), 1),
        }

    # ---------------------------------------------------------------------------------
    def _shap_background(self, n=None):
        """A sample of TRAINING images, cached, as SHAP's reference distribution."""
        if self._background is None:
            n = n or XAI.SHAP_BACKGROUND
            splits = C.load_splits()
            rng = np.random.default_rng(C.SEED)
            idx = rng.choice(len(splits["train"]["files"]), n, replace=False)
            _, bg = C.load_images([splits["train"]["files"][i] for i in idx],
                                  self.img_size, self.spec["prep"])
            self._background = bg
        return self._background

    def explain(self, image, methods=("gradcam",), predicted_class=None):
        """Attribution overlays for the requested methods.

        Grad-CAM costs about a second; LIME needs a thousand perturbed forward passes and
        SHAP a hundred gradient samples, which is why the caller chooses. All three explain
        the PREDICTED class, so a warm region always means "evidence for what this model
        decided" rather than always meaning "evidence of infection" -- which would render
        an empty map on any confidently-uninfected cell.
        """
        display, x = self._prepare(image)
        if predicted_class is None:
            p = float(self.model.predict(x, verbose=0).reshape(-1)[0])
            predicted_class = int(p >= self.decision_threshold)

        out = {"predicted_class": C.CLASS_NAMES[predicted_class], "timings_ms": {}}
        raw = display.astype(np.float32)

        if "gradcam" in methods:
            t0 = time.time()
            cam = XAI.gradcam(self._grad_model, x[0], predicted_class)
            out["gradcam"] = XAI.overlay(raw, cam)
            out["gradcam_map"] = cam
            out["timings_ms"]["gradcam"] = round(1000 * (time.time() - t0), 1)

        if "lime" in methods:
            t0 = time.time()
            pos, _signed, segments = XAI.lime_explain(
                self.model, raw, self.spec["prep"], self.img_size, predicted_class)
            out["lime"] = XAI.overlay(raw, pos)
            out["lime_map"] = pos
            out["lime_superpixels"] = int(segments.max() + 1)
            out["timings_ms"]["lime"] = round(1000 * (time.time() - t0), 1)

        if "shap" in methods:
            t0 = time.time()
            pos, signed, method = XAI.shap_explain(
                self.model, x[0], self._shap_background(), predicted_class)
            out["shap"] = XAI.overlay(raw, pos)
            out["shap_map"] = pos
            out["shap_method"] = method
            out["timings_ms"]["shap"] = round(1000 * (time.time() - t0), 1)

        # Cross-method agreement, when more than one map is available. Same measure the
        # paper reports, so a user sees the number in the same units as Table 6.
        pairs = [("gradcam", "shap"), ("gradcam", "lime"), ("lime", "shap")]
        agree = {}
        for a, b in pairs:
            ka, kb = a + "_map", b + "_map"
            if ka in out and kb in out:
                agree["%s_vs_%s" % (a, b)] = XAI.agreement(out[ka], out[kb], self.img_size)
        if agree:
            out["agreement"] = agree
            out["agreement_random_baseline"] = XAI.TOP_FRAC / (2 - XAI.TOP_FRAC)
        return out

    def describe(self):
        """What is actually being served -- printed at start-up so drift is visible."""
        lines = [
            "model              : %s (%s)" % (self.key, self.spec["label"]),
            "weights            : models/%s" % self.spec["file"],
            "input              : %dpx, %s preprocessing"
            % (self.img_size, self.spec["prep"]),
            "decision threshold : %.4f  (%s)" % (self.decision_threshold,
                                                 self.threshold_source),
            "test-time aug      : %s" % ("4-view dihedral" if self.use_tta else "off"),
            "MC Dropout         : T=%d, %d Dropout layers sampled, %d BatchNorm pinned%s"
            % (self.t_passes, self._n_drop, self._n_bn,
               ", deterministic trunk cached" if self._trunk is not None else ""),
        ]
        if self.tau_low is not None:
            lines.append("triage thresholds  : tau_low=%.6g  tau_high=%.6g"
                         % (self.tau_low, self.tau_high))
            lines.append("triage scheme      : %s" % self.triage_source)
            for z, r in self.zone_reference.items():
                lines.append("  %-6s held-out test: %5.2f%% of cases, %5.2f%% accuracy"
                             % (z, 100 * r["fraction"], 100 * (r["accuracy"] or 0)))
        else:
            lines.append("triage thresholds  : NOT CALIBRATED — run step3_mcdropout.py")
        return "\n".join(lines)


def available_models():
    """Registry keys whose weights are actually present on disk."""
    return [k for k, s in C.MODEL_REGISTRY.items()
            if os.path.exists(os.path.join(C.MODELS_DIR, s["file"]))]


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    C.banner("serve.py self-check — %s" % key)
    print("available models: %s\n" % ", ".join(available_models()))
    p = MalariaPredictor(key)
    print(p.describe())

    # Score a handful of real test images end to end, so the check exercises the same path
    # a request takes rather than a synthetic array.
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    splits = C.load_splits()
    y = np.array(splits["test"]["labels"])
    rng = np.random.default_rng(C.SEED)
    idx = rng.choice(len(y), 6, replace=False)
    print("\n%-12s %-11s %-11s %8s %10s %-7s %6s"
          % ("truth", "predicted", "p(uninf)", "conf", "sigma^2", "zone", "ms"))
    print("-" * 76)
    ok = 0
    for i in idx:
        img = img_to_array(load_img(splits["test"]["files"][i])).astype(np.uint8)
        r = p.predict(img)
        ok += int((r["label"] == C.CLASS_NAMES[y[i]]))
        print("%-12s %-11s %11.4f %7.1f%% %10.2e %-7s %6.0f"
              % (C.CLASS_NAMES[y[i]], r["label"], r["probability_uninfected"],
                 r["confidence_percent"], r["uncertainty_sigma2"], r["triage_zone"],
                 r["latency_ms"]))
    print("\n%d/%d correct" % (ok, len(idx)))

    print("\nexplaining one image with all three methods ...")
    img = img_to_array(load_img(splits["test"]["files"][idx[0]])).astype(np.uint8)
    e = p.explain(img, methods=("gradcam", "lime", "shap"))
    print("  predicted class : %s" % e["predicted_class"])
    print("  timings (ms)    : %s" % e["timings_ms"])
    for name, a in e.get("agreement", {}).items():
        print("  %-18s IoU %.3f (random baseline %.3f)"
              % (name, a["iou"], e["agreement_random_baseline"]))
    print("\nserve.py OK")
