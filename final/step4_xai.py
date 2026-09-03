"""
Step 4 -- multi-method explainability: Grad-CAM, LIME and SHAP, cross-validated.

Why three methods rather than one. Each makes a different approximation and therefore
fails differently, and an explanation that is an artifact of one method's approximation
looks exactly like an explanation that reflects the model:

  * Grad-CAM is fast and architecture-aware, but its spatial resolution is capped by the
    last convolutional feature map -- 8x8 for the 64px CNNs, 3x3 for the 96px backbones.
    A 3x3 map upsampled to 96x96 cannot localise anything smaller than a third of the cell.
  * LIME is model-agnostic and needs no gradients, but its superpixel segmentation can
    split a single parasite body across several segments, or merge it into a large
    background segment, in which case the attribution is about the segmentation and not
    about the model.
  * SHAP is the most theoretically grounded -- Shapley values satisfy efficiency and
    symmetry -- but it is the most expensive, and on 64x64 inputs its pixel-level
    attributions are visibly noisier than the other two.

So the analysis reports where they AGREE, and quantifies it against a defined null: each
method's attribution is resampled to a common per-pixel grid, the top 20% of PIXELS by
attribution is taken as that method's evidence region, and the regions are compared by
IoU. Equal-size regions are what makes the null well defined: two independent 20% regions
overlap with expected IoU 0.11, and that is the number every result here is read against.
All three methods explain the model's PREDICTED class, so no panel is ever empty.

The images explained are chosen once and shared by all four models, so the panels compare
models rather than comparing different images. They are stratified over the outcomes that
matter for the paper's argument: correct parasitized, correct uninfected, false positive,
missed infection, and -- the case that closes the loop with Section 3.5 -- the images
MC Dropout flagged as most uncertain.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

import numpy as np

# Grad-CAM costs one backward pass, so it runs on a sample large enough to say something
# statistical: N_PER_CATEGORY images in each outcome category. LIME and SHAP cost hundreds
# of forward passes each, so they run on N_SLOW images drawn round-robin ACROSS the
# categories -- a subset of the same selection, never a different one, and deliberately not
# just the first N_SLOW entries, which would all come from the first two categories and
# would make the per-category agreement table cover only those.
#
# The size matters for one specific claim. The paper states that Grad-CAM attributions
# become diffuse on missed infections. Three images per category cannot resolve that, and
# the raw comparison is confounded: Grad-CAM here explains the PREDICTED class, and
# "evidence for uninfected" is intrinsically spread over the whole cell while "evidence for
# parasitized" is a spot. Any comparison that mixes predicted classes measures that
# instead. So the diffuseness analysis is run within predicted class, on enough images per
# cell for a rank test to mean something.
N_PER_CATEGORY = 25
N_FIGURE_PER_CATEGORY = 3
N_SLOW = 10
LIME_SAMPLES = 1000
LIME_FEATURES = 6
SHAP_BACKGROUND = 50
SHAP_SAMPLES = 100
TOP_FRAC = 0.20   # fraction of PIXELS defining each method's evidence region (agreement)
TOP_MASS = 0.20   # fraction of attribution MASS -- reported as a peakedness statistic only
RNG = np.random.default_rng(C.SEED)


# --------------------------------------------------------------------------------------
# Image selection
# --------------------------------------------------------------------------------------
def select_images(splits):
    """Pick a fixed, stratified set of test images for every model to explain.

    Selection is driven by the ensemble's TTA probabilities where available, so the
    categories mean the same thing for all four models' panels. Uncertainty comes from
    whichever MC Dropout run is on disk.
    """
    y = np.array(splits["test"]["labels"])
    files = np.array(splits["test"]["files"])

    ref = None
    for key in ("ensemble", "densenet121", "cnn_v2", "cnn_v1"):
        p = os.path.join(C.PROBS_DIR, "%s_probs.npz" % key)
        if os.path.exists(p):
            z = np.load(p)
            ref = z["test"].mean(axis=0)
            ref_key = key
            break
    if ref is None:
        raise FileNotFoundError("no cached probabilities -- run step2_evaluate.py first")
    print("[info] categories defined by %s TTA probabilities" % ref_key)

    pred = (ref >= 0.5).astype(int)
    cats = {
        # Confidence here is distance from the cutoff, so "most confident correct" picks
        # textbook cases rather than borderline ones that happened to land right.
        "correct_parasitized": np.where((y == C.PARASITIZED) & (pred == C.PARASITIZED))[0],
        "correct_uninfected": np.where((y == C.UNINFECTED) & (pred == C.UNINFECTED))[0],
        "false_positive": np.where((y == C.UNINFECTED) & (pred == C.PARASITIZED))[0],
        "missed_infection": np.where((y == C.PARASITIZED) & (pred == C.UNINFECTED))[0],
    }
    score = np.abs(ref - 0.5)
    chosen = []
    for cat, idx in cats.items():
        if len(idx) == 0:
            print("[warn] category %s is empty" % cat)
            continue
        if cat.startswith("correct"):
            pick = idx[np.argsort(-score[idx])][:N_PER_CATEGORY]        # most confident
        else:
            pick = idx[np.argsort(-score[idx])][:N_PER_CATEGORY]        # most confidently wrong
        for i in pick:
            chosen.append({"index": int(i), "category": cat, "file": str(files[i]),
                           "true": int(y[i]), "ref_prob": float(ref[i])})

    # High-uncertainty cases, which is the category that ties this section back to triage.
    mc = None
    for key in ("densenet121", "cnn_v2", "cnn_v1", "resnet50"):
        p = os.path.join(C.PROBS_DIR, "%s_mc.npz" % key)
        if os.path.exists(p):
            mc = np.load(p)["var_test"]
            mc_key = key
            break
    if mc is not None:
        print("[info] high-uncertainty cases taken from %s MC Dropout variance" % mc_key)
        already = {c["index"] for c in chosen}
        for i in np.argsort(-mc):
            if int(i) in already:
                continue
            chosen.append({"index": int(i), "category": "high_uncertainty",
                           "file": str(files[i]), "true": int(y[i]),
                           "ref_prob": float(ref[i]), "mc_variance": float(mc[i])})
            already.add(int(i))
            if sum(1 for c in chosen if c["category"] == "high_uncertainty") >= N_PER_CATEGORY:
                break
    else:
        print("[warn] no MC Dropout output on disk -- skipping the high-uncertainty panel")
    return chosen


# --------------------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------------------
def make_gradcam_model(model, layer_name):
    """Build the two-output gradient model once. Rebuilding it per image re-traces the
    whole network on every call, which dominates the runtime of this step."""
    import tensorflow as tf
    # model.outputs[0], not model.output: for models deserialised from disk Keras 3
    # returns the latter as a one-element LIST, which silently nests inside the new
    # model's output structure and makes the prediction unindexable downstream.
    target = model.get_layer(layer_name).output
    if isinstance(target, (list, tuple)):
        target = target[0]
    return tf.keras.models.Model(model.inputs, [target, model.outputs[0]])


def gradcam(grad_model, x, predicted_class):
    """Grad-CAM heatmap for the PREDICTED class, normalised to [0,1].

    Explaining the predicted class rather than always explaining "Parasitized" is not a
    cosmetic choice. Grad-CAM rectifies its output, keeping only positive evidence, so on
    a cell the model confidently calls uninfected there is no positive evidence for
    "parasitized" anywhere and the map comes out identically zero. An earlier version of
    this script always differentiated the Parasitized score and produced empty heatmaps on
    exactly the images where the model was most certain -- three of every six explained
    images for CNN v2 and DenseNet121 -- which then poisoned every agreement statistic
    computed from them.

    The network emits P(Uninfected), so the score differentiated is the output itself when
    the prediction is Uninfected and (1 - output) when it is Parasitized. Warm regions
    therefore always mean "evidence for what this model decided", and each panel is
    labelled with which class that was.
    """
    import tensorflow as tf
    xb = tf.convert_to_tensor(x[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(xb, training=False)
        score = preds[:, 0] if predicted_class == C.UNINFECTED else 1.0 - preds[:, 0]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))[0]              # channel importances
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1).numpy()
    cam = np.maximum(cam, 0)                                     # only positive evidence
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


# --------------------------------------------------------------------------------------
# LIME
# --------------------------------------------------------------------------------------
def lime_explain(model, raw_img, prep, img_size, predicted_class):
    """LIME attribution as a per-pixel map in [0,1].

    `raw_img` is in display space (0-255 float); preprocessing happens inside the
    classifier callback because LIME perturbs the image it is handed, and it must perturb
    the picture rather than the normalised tensor -- greying out a superpixel has to mean
    "occlude this part of the cell", not "set this region to whatever 0 maps to after
    mean subtraction".
    """
    from lime import lime_image
    from skimage.segmentation import slic

    pre = C.preprocess_fn(prep)

    def classifier_fn(batch):
        p = model.predict(pre(batch.astype(np.float32).copy()), verbose=0).reshape(-1)
        # LIME wants class-probability columns; column 0 is Parasitized to match the
        # dataset's label convention.
        return np.stack([1.0 - p, p], axis=1)

    # SLIC with an explicit segment count rather than LIME's default quickshift: on a
    # 64x64 cell quickshift's default parameters routinely return 2-4 segments, one of
    # which is the entire cell, which makes the explanation vacuous.
    # LIME hands the segmenter the image in the space it was given (0-255 here), while
    # SLIC's compactness parameter is calibrated for [0,1] input, so it is scaled inside.
    segmenter = lambda im: slic(im / 255.0, n_segments=60, compactness=8.0,
                                sigma=1.0, start_label=0, channel_axis=-1)

    explainer = lime_image.LimeImageExplainer(random_state=C.SEED)
    exp = explainer.explain_instance(
        raw_img.astype(np.double), classifier_fn,
        labels=(predicted_class,), top_labels=None, hide_color=0,
        num_samples=LIME_SAMPLES, num_features=LIME_FEATURES,
        segmentation_fn=segmenter, random_seed=C.SEED, batch_size=64)

    # Paint each superpixel with its local linear weight for the predicted class, then
    # keep the positive part so the map means the same thing as the Grad-CAM map.
    segments = exp.segments
    weights = dict(exp.local_exp[predicted_class])
    heat = np.zeros(segments.shape, dtype=np.float32)
    for seg_id, w in weights.items():
        heat[segments == seg_id] = w
    pos = np.maximum(heat, 0)
    if pos.max() > 0:
        pos = pos / pos.max()
    return pos, heat, segments


# --------------------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------------------
def expected_gradients(model, x, background, predicted_class,
                       n_samples=SHAP_SAMPLES, seed=C.SEED):
    """Expected-gradients attribution -- a self-contained SHAP GradientExplainer.

    phi_i = E_{x' ~ background, a ~ U(0,1)} [ (x_i - x'_i) * d f(x' + a (x - x')) / d x_i ]

    This is the estimator `shap.GradientExplainer` implements. It is reimplemented here
    because that class reaches into TensorFlow's graph internals and does not survive
    every Keras 3 point release; a direct GradientTape version depends only on public API,
    so the pipeline cannot lose its SHAP panel to an upstream refactor. `shap` is still
    tried first (see `shap_explain`) and this runs when it fails.

    The target is the predicted class's score, matching Grad-CAM and LIME.
    """
    import tensorflow as tf
    rng = np.random.default_rng(seed)
    total = np.zeros_like(x, dtype=np.float32)
    xt = tf.convert_to_tensor(x[None, ...], dtype=tf.float32)

    for _ in range(n_samples):
        ref = background[rng.integers(0, len(background))]
        alpha = float(rng.random())
        rt = tf.convert_to_tensor(ref[None, ...], dtype=tf.float32)
        point = rt + alpha * (xt - rt)
        with tf.GradientTape() as tape:
            tape.watch(point)
            p = model(point, training=False)[:, 0]
            out = p if predicted_class == C.UNINFECTED else 1.0 - p
        g = tape.gradient(out, point)[0].numpy()
        total += (x - ref) * g

    return total / n_samples


def shap_explain(model, x, background, predicted_class):
    """Per-pixel Shapley attribution, via the `shap` package when it works.

    Returns (positive_map_in_[0,1], signed_map, method_name). The signed map is kept
    because SHAP's negative attributions -- pixels arguing AGAINST infection -- are a real
    part of what distinguishes it from Grad-CAM, which is rectified by construction.
    """
    method = "shap.GradientExplainer"
    try:
        import shap
        explainer = shap.GradientExplainer(model, background)
        raw = explainer.shap_values(x[None, ...], nsamples=SHAP_SAMPLES)
        arr = raw[0] if isinstance(raw, list) else raw
        arr = np.asarray(arr).reshape((-1,) + x.shape[:2] + (x.shape[2],))[0]
        # shap attributes the model output, which is P(Uninfected). Flip the sign when
        # the prediction is Parasitized, so positive always means "evidence for what the
        # model decided" -- the same convention Grad-CAM and LIME use here.
        signed = arr.sum(axis=-1)
        if predicted_class == C.PARASITIZED:
            signed = -signed
    except Exception as exc:                                # noqa: BLE001
        print("        shap.GradientExplainer unavailable (%s: %s) -- using the built-in "
              "expected-gradients estimator" % (type(exc).__name__, str(exc)[:120]))
        method = "expected_gradients (built-in)"
        signed = expected_gradients(model, x, background, predicted_class).sum(axis=-1)

    pos = np.maximum(signed, 0)
    if pos.max() > 0:
        pos = pos / pos.max()
    return pos, signed, method


# --------------------------------------------------------------------------------------
# Cross-method agreement
# --------------------------------------------------------------------------------------
def top_pixel_region(heat, frac=TOP_FRAC):
    """Boolean mask of the highest-attribution `frac` of PIXELS. Equal size by construction.

    This is the region definition the agreement statistics use, and the reason is that the
    obvious alternative does not work. Defining the region by attribution MASS -- the
    pixels holding the top 20% of the total -- sounds fairer, but the three methods differ
    enormously in how peaked they are: on a 96x96 DenseNet121 input, Grad-CAM's top-20%
    mass covered 1,350 pixels while SHAP's covered 78. The intersection over union of a
    78-pixel set with a 1,350-pixel set cannot exceed 0.058 no matter how perfectly the
    small one sits inside the large one, so every measurement was reporting the size
    mismatch rather than the spatial agreement, and all of them fell below what should have
    been the random-chance floor.

    Taking a fixed fraction of pixels makes both regions the same size, which restores the
    null: two independent regions each covering a fraction f of the image overlap with
    expected IoU f / (2 - f), or 0.111 at f = 0.20. The mass-based numbers are still
    recorded alongside, but as a descriptive statistic about peakedness rather than as an
    agreement measure.
    """
    h = np.asarray(heat, dtype=np.float64)
    if h.max() <= 0:
        return np.zeros(h.shape, dtype=bool)
    flat = h.ravel()
    k = max(int(round(frac * flat.size)), 1)
    mask = np.zeros(flat.shape, dtype=bool)
    mask[np.argsort(-flat)[:k]] = True
    return mask.reshape(h.shape)


def top_mass_region(heat, frac=TOP_MASS):
    """Boolean mask of the pixels holding the top `frac` of total attribution mass.

    Kept only to report how concentrated each method's attribution is -- see
    `top_pixel_region` for why this is not used to measure agreement.
    """
    h = np.asarray(heat, dtype=np.float64)
    if h.max() <= 0:
        return np.zeros(h.shape, dtype=bool)
    flat = h.ravel()
    order = np.argsort(-flat)
    csum = np.cumsum(flat[order])
    k = int(np.searchsorted(csum, frac * csum[-1])) + 1
    mask = np.zeros(flat.shape, dtype=bool)
    mask[order[:k]] = True
    return mask.reshape(h.shape)


def resize_to(heat, size):
    import cv2
    return cv2.resize(np.asarray(heat, dtype=np.float32), (size, size),
                      interpolation=cv2.INTER_LINEAR)


def agreement(map_a, map_b, size):
    """Spatial agreement between two attribution maps, resampled to a common grid.

    `iou` is the headline: equal-size top-TOP_FRAC-of-pixels regions, so the null is
    TOP_FRAC / (2 - TOP_FRAC) and the number means what a reader expects. Containment,
    Pearson and Spearman sit beside it because they fail differently -- the correlations
    are threshold-free but sensitive to the resolution gap between a 3x3 Grad-CAM map and
    a per-pixel SHAP map, while IoU is not.

    `degenerate` marks a comparison where one map is identically zero, so nothing is
    actually being compared; those are excluded from the reported means rather than
    averaged in as zeros.
    """
    a, b = resize_to(map_a, size), resize_to(map_b, size)
    degenerate = bool(a.max() <= 0 or b.max() <= 0)

    ma, mb = top_pixel_region(a), top_pixel_region(b)
    inter, union = int((ma & mb).sum()), int((ma | mb).sum())

    qa, qb = top_mass_region(a), top_mass_region(b)
    a_mass = float(a[mb].sum() / a.sum()) if a.sum() > 0 else 0.0
    b_mass = float(b[ma].sum() / b.sum()) if b.sum() > 0 else 0.0

    af, bf = a.ravel(), b.ravel()
    corr = float(np.corrcoef(af, bf)[0, 1]) if af.std() > 0 and bf.std() > 0 else 0.0
    try:
        import warnings
        from scipy.stats import spearmanr, ConstantInputWarning
        with warnings.catch_warnings():
            # A constant map has no defined rank correlation. That case is already
            # recorded by `degenerate`; the warning adds nothing but log noise.
            warnings.simplefilter("ignore", ConstantInputWarning)
            rho = float(spearmanr(af, bf).statistic)
        if not np.isfinite(rho):
            rho = 0.0
    except Exception:                                        # noqa: BLE001
        rho = 0.0

    return {
        "iou": float(inter / union) if union else 0.0,
        "degenerate": degenerate,
        "a_mass_in_b_region": a_mass,
        "b_mass_in_a_region": b_mass,
        "pixel_correlation": corr,
        "spearman": rho,
        "region_pixels_a": int(ma.sum()), "region_pixels_b": int(mb.sum()),
        # How concentrated each method is: pixels holding TOP_MASS of the attribution.
        "mass_pixels_a": int(qa.sum()), "mass_pixels_b": int(qb.sum()),
    }


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def overlay(raw, heat, alpha=0.45):
    """Composite a heatmap over the cell image with the JET colormap."""
    import cv2
    img = np.uint8(np.clip(raw, 0, 255))
    h = resize_to(heat, img.shape[0])
    h = np.uint8(255 * np.clip(h, 0, 1))
    colored = cv2.cvtColor(cv2.applyColorMap(h, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1 - alpha, colored, alpha, 0)


CATEGORY_TITLES = {
    "correct_parasitized": "Correct\nParasitized",
    "correct_uninfected": "Correct\nUninfected",
    "false_positive": "False Positive",
    "missed_infection": "Missed Infection",
    "high_uncertainty": "High Uncertainty",
}


def figure_gradcam_grid(results, chosen, model_keys):
    """One row per model, one column per explained image: how the four models look at it."""
    import matplotlib.pyplot as plt
    n_img = len(chosen)
    n_row = len(model_keys) + 1
    fig, axes = plt.subplots(n_row, n_img, figsize=(1.55 * n_img, 1.75 * n_row))
    axes = np.atleast_2d(axes)

    for j, item in enumerate(chosen):
        raw = results["_raw_display"][j]
        ax = axes[0, j]
        ax.imshow(np.uint8(raw))
        ax.set_title(CATEGORY_TITLES.get(item["category"], item["category"]), fontsize=7)
        ax.axis("off")
        if j == 0:
            ax.text(-0.18, 0.5, "Input", transform=ax.transAxes, rotation=90,
                    va="center", ha="center", fontsize=8, weight="bold")

    for i, key in enumerate(model_keys, start=1):
        for j, _item in enumerate(chosen):
            ax = axes[i, j]
            entry = results[key]["images"][j]
            ax.imshow(overlay(results["_raw_display"][j], np.array(entry["gradcam"])))
            ax.axis("off")
            ax.set_title("p(par)=%.2f  %s"
                         % (1 - entry["prob"],
                            entry.get("explained_class", "")[:5]), fontsize=6)
            if j == 0:
                ax.text(-0.18, 0.5, C.display_name(key), transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=8, weight="bold")

    fig.suptitle("Grad-CAM: evidence for each model's PREDICTED class, same images "
                 "across all models", fontsize=11, y=0.995)
    fig.tight_layout()
    C.save_fig(fig, "xai_gradcam_all_models")


def figure_method_comparison(results, chosen, key):
    """Input / Grad-CAM / LIME / SHAP for one model, on the slow-method subset.

    The subset is found by asking which images actually have a LIME map, not by assuming
    it is the first N_SLOW entries. Those two stopped being the same thing when the slow
    methods moved to a round-robin over outcome categories: the selected indices are now
    spread through the list, so `range(N_SLOW)` picked up only the couple that happened to
    fall at the front and drew a figure of two columns from a single category.
    """
    import matplotlib.pyplot as plt
    items = [i for i in range(len(chosen))
             if results[key]["images"][i].get("lime") is not None]
    if not items:
        return
    fig, axes = plt.subplots(4, len(items), figsize=(1.7 * len(items), 7.0))
    axes = np.atleast_2d(axes)
    rows = ["Input", "Grad-CAM", "LIME", "SHAP"]

    for col, j in enumerate(items):
        entry = results[key]["images"][j]
        raw = results["_raw_display"][j]
        panels = [np.uint8(raw),
                  overlay(raw, np.array(entry["gradcam"])),
                  overlay(raw, np.array(entry["lime"])),
                  overlay(raw, np.array(entry["shap"]))]
        for row in range(4):
            ax = axes[row, col]
            ax.imshow(panels[row])
            ax.axis("off")
            if row == 0:
                ax.set_title(CATEGORY_TITLES.get(chosen[j]["category"], ""), fontsize=7)
            if col == 0:
                ax.text(-0.2, 0.5, rows[row], transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=9, weight="bold")

    fig.suptitle("%s -- three XAI methods explaining the predicted class"
                 % C.display_name(key), fontsize=11, y=0.997)
    fig.tight_layout()
    C.save_fig(fig, "xai_methods_%s" % key)


# --------------------------------------------------------------------------------------
def main():
    C.configure_threads()
    import tensorflow as tf

    C.banner("Step 4 -- Grad-CAM, LIME and SHAP")
    splits = C.load_splits()
    chosen = select_images(splits)
    print("[info] %d images selected: %s"
          % (len(chosen), ", ".join(sorted({c["category"] for c in chosen}))))

    keys = [k for k in C.PLOT_ORDER
            if k in C.MODEL_REGISTRY
            and os.path.exists(os.path.join(C.MODELS_DIR, C.MODEL_REGISTRY[k]["file"]))]

    # Round-robin across categories so LIME/SHAP cover every outcome, not just the first.
    cats_in_order = []
    for c in chosen:
        if c["category"] not in cats_in_order:
            cats_in_order.append(c["category"])
    per_cat = {c: [i for i, item in enumerate(chosen) if item["category"] == c]
               for c in cats_in_order}
    slow_idx, rr = [], 0
    while len(slow_idx) < min(N_SLOW, len(chosen)):
        added = False
        for c in cats_in_order:
            if rr < len(per_cat[c]):
                slow_idx.append(per_cat[c][rr])
                added = True
                if len(slow_idx) >= min(N_SLOW, len(chosen)):
                    break
        if not added:
            break
        rr += 1
    slow_set = set(slow_idx)
    fig_idx = [i for c in cats_in_order for i in per_cat[c][:N_FIGURE_PER_CATEGORY]]

    paths = [c["file"] for c in chosen]
    results = {"_selected": chosen, "_settings": {
        "n_images": len(chosen), "n_per_category": N_PER_CATEGORY,
        "n_slow_methods": len(slow_idx),
        "slow_subset": "round-robin across outcome categories",
        "lime_samples": LIME_SAMPLES, "lime_features": LIME_FEATURES,
        "shap_background": SHAP_BACKGROUND, "shap_samples": SHAP_SAMPLES,
        "top_pixel_fraction": TOP_FRAC,
        "top_mass_fraction": TOP_MASS,
        "random_iou_baseline": round(TOP_FRAC / (2 - TOP_FRAC), 4),
        "iou_definition": ("equal-size regions: the top %.0f%% of pixels by attribution from each method" % (100 * TOP_FRAC)),
    }}

    # Display images are rendered once at 96px so every panel in every figure shows the
    # same picture, independent of what resolution each model consumes.
    disp_raw, _ = C.load_images(paths, 96, "rescale")
    results["_raw_display"] = disp_raw

    for key in keys:
        spec = C.MODEL_REGISTRY[key]
        C.banner("%s (%dpx, %s) -- Grad-CAM on %d images, LIME+SHAP on %d"
                 % (key, spec["img_size"], spec["prep"], len(chosen), min(N_SLOW, len(chosen))))
        model = C.load_model(key)
        size = spec["img_size"]
        raw, xs = C.load_images(paths, size, spec["prep"])

        # SHAP background: a random sample of TRAINING images, which is the reference
        # distribution the attribution is measured against. Training rather than test, so
        # the explanation baseline is not drawn from the evaluation set.
        bg_idx = RNG.choice(len(splits["train"]["files"]), SHAP_BACKGROUND, replace=False)
        _, bg = C.load_images([splits["train"]["files"][i] for i in bg_idx], size, spec["prep"])

        grad_model = make_gradcam_model(model, spec["gradcam_layer"])
        probs = model.predict(xs, verbose=0).reshape(-1)
        images, shap_method = [], None
        t0 = time.time()

        for j, item in enumerate(chosen):
            pred_class = int(probs[j] >= 0.5)
            cam = gradcam(grad_model, xs[j], pred_class)
            rec = {"index": item["index"], "category": item["category"],
                   "true": item["true"], "prob": float(probs[j]),
                   "predicted": pred_class,
                   "explained_class": C.CLASS_NAMES[pred_class],
                   "gradcam": cam.tolist(), "gradcam_shape": list(cam.shape)}

            if j in slow_set:
                lime_pos, _lime_signed, segments = lime_explain(
                    model, raw[j], spec["prep"], size, pred_class)
                shap_pos, shap_signed, shap_method = shap_explain(model, xs[j], bg, pred_class)
                rec["lime"] = lime_pos.tolist()
                rec["shap"] = shap_pos.tolist()
                rec["n_superpixels"] = int(segments.max() + 1)
                rec["shap_negative_mass_fraction"] = float(
                    np.abs(np.minimum(shap_signed, 0)).sum()
                    / (np.abs(shap_signed).sum() + 1e-12))
                rec["agreement"] = {
                    "gradcam_vs_shap": agreement(cam, shap_pos, size),
                    "gradcam_vs_lime": agreement(cam, lime_pos, size),
                    "lime_vs_shap": agreement(lime_pos, shap_pos, size),
                }
                print("        slow %d/%d  %-20s gradcam-shap IoU %.3f | gradcam-lime IoU %.3f"
                      % (sorted(slow_set).index(j) + 1, len(slow_set), item["category"],
                         rec["agreement"]["gradcam_vs_shap"]["iou"],
                         rec["agreement"]["gradcam_vs_lime"]["iou"]), flush=True)
            images.append(rec)

        # Grad-CAM diffuseness. The paper claims attributions spread out on the cases the
        # model gets wrong; this is the number behind that claim. Normalised entropy is
        # 1.0 for a perfectly flat map and near 0 for a single hot spot, so it is
        # comparable across the 8x8 and 3x3 feature maps the models actually produce.
        for rec in images:
            cam = np.array(rec["gradcam"], dtype=np.float64)
            s = cam.sum()
            if s > 0:
                p = (cam / s).ravel()
                nz = p[p > 0]
                rec["gradcam_entropy_normalised"] = float(
                    -(nz * np.log(nz)).sum() / np.log(len(p)))
            else:
                rec["gradcam_entropy_normalised"] = None

        by_cat = {}
        for rec in images:
            by_cat.setdefault(rec["category"], []).append(rec)
        ent = lambda recs: [r["gradcam_entropy_normalised"] for r in recs
                            if r["gradcam_entropy_normalised"] is not None]
        diffuseness = {cat: float(np.mean(ent(recs))) for cat, recs in by_cat.items()
                       if ent(recs)}

        # The claim under test is "attributions become diffuse when the model is wrong".
        # Comparing categories directly cannot test it, because Grad-CAM explains the
        # PREDICTED class and evidence for "uninfected" is intrinsically spread over the
        # whole cell while evidence for "parasitized" is a spot -- so a raw
        # missed-infection vs correct-parasitized comparison mostly measures which class
        # was predicted. The test is therefore run WITHIN each predicted class.
        from scipy.stats import mannwhitneyu
        controlled = {}
        valid = [r for r in images if r["gradcam_entropy_normalised"] is not None]
        for pc in (C.PARASITIZED, C.UNINFECTED):
            sub = [r for r in valid if r["predicted"] == pc]
            corr = [r["gradcam_entropy_normalised"] for r in sub if r["true"] == r["predicted"]]
            wrong = [r["gradcam_entropy_normalised"] for r in sub if r["true"] != r["predicted"]]
            cell = {"n_correct": len(corr), "n_wrong": len(wrong),
                    "mean_correct": float(np.mean(corr)) if corr else None,
                    "mean_wrong": float(np.mean(wrong)) if wrong else None}
            if len(corr) >= 3 and len(wrong) >= 3:
                u = mannwhitneyu(wrong, corr, alternative="two-sided")
                cell["mannwhitney_p"] = float(u.pvalue)
                cell["direction"] = ("wrong MORE diffuse" if np.mean(wrong) > np.mean(corr)
                                     else "wrong MORE concentrated")
                cell["significant_at_05"] = bool(u.pvalue < 0.05)
            controlled[C.CLASS_NAMES[pc]] = cell

        pred_par = [r["gradcam_entropy_normalised"] for r in valid
                    if r["predicted"] == C.PARASITIZED]
        pred_uni = [r["gradcam_entropy_normalised"] for r in valid
                    if r["predicted"] == C.UNINFECTED]
        controlled["_predicted_class_effect"] = {
            "mean_when_predicting_parasitized": float(np.mean(pred_par)) if pred_par else None,
            "mean_when_predicting_uninfected": float(np.mean(pred_uni)) if pred_uni else None,
            "note": ("the size of the confound the within-class test controls for; where "
                     "this gap is large, any uncontrolled diffuseness comparison is "
                     "measuring the predicted class rather than correctness"),
        }

        explained = [r for r in images if "agreement" in r]
        summary = {}
        for pair in ("gradcam_vs_shap", "gradcam_vs_lime", "lime_vs_shap"):
            # Only comparisons where both maps are non-empty. Averaging a degenerate
            # comparison in as a zero would report "the methods disagree" when in fact
            # nothing was compared.
            usable = [r["agreement"][pair] for r in explained
                      if not r["agreement"][pair]["degenerate"]]
            if not usable:
                summary[pair] = {"n_images": 0, "mean_iou": None}
                continue
            summary[pair] = {
                "n_images": len(usable),
                "n_degenerate_excluded": len(explained) - len(usable),
                "mean_iou": float(np.mean([a["iou"] for a in usable])),
                "mean_spearman": float(np.mean([a["spearman"] for a in usable])),
                "mean_pixel_correlation": float(
                    np.mean([a["pixel_correlation"] for a in usable])),
                "mean_a_mass_in_b_region": float(
                    np.mean([a["a_mass_in_b_region"] for a in usable])),
                "mean_mass_pixels_a": float(np.mean([a["mass_pixels_a"] for a in usable])),
                "mean_mass_pixels_b": float(np.mean([a["mass_pixels_b"] for a in usable])),
            }
        # The paper's claim is specifically about parasitized cells, so the agreement on
        # those is broken out rather than being diluted by the uninfected panels.
        by_cat_agree = {}
        for cat in sorted({r["category"] for r in explained}):
            sub = [r["agreement"]["gradcam_vs_shap"] for r in explained
                   if r["category"] == cat and not r["agreement"]["gradcam_vs_shap"]["degenerate"]]
            if sub:
                by_cat_agree[cat] = {"n": len(sub),
                                     "mean_iou": float(np.mean([a["iou"] for a in sub]))}
        summary["gradcam_vs_shap_by_category"] = by_cat_agree

        results[key] = {
            "label": spec["label"],
            "img_size": size,
            "gradcam_layer": spec["gradcam_layer"],
            "gradcam_map_shape": images[0]["gradcam_shape"],
            "shap_method": shap_method,
            "elapsed_seconds": time.time() - t0,
            "images": images,
            "agreement_summary": summary,
            "gradcam_diffuseness_by_category": diffuseness,
            "gradcam_diffuseness_controlled": controlled,
        }
        fmt = lambda p: ("n/a" if summary[p]["mean_iou"] is None
                         else "%.3f (n=%d)" % (summary[p]["mean_iou"], summary[p]["n_images"]))
        print("      mean IoU vs %.3f random baseline: gradcam-shap %s | gradcam-lime %s "
              "| lime-shap %s"
              % (TOP_FRAC / (2 - TOP_FRAC), fmt("gradcam_vs_shap"),
                 fmt("gradcam_vs_lime"), fmt("lime_vs_shap")))
        print("      Grad-CAM diffuseness by category: %s"
              % {k: round(v, 3) for k, v in diffuseness.items()})
        for cls, cell in controlled.items():
            if cls.startswith("_") or cell.get("mean_wrong") is None:
                continue
            print("      predicted %-11s correct %.3f (n=%d) vs wrong %.3f (n=%d)  %s"
                  % (cls, cell["mean_correct"], cell["n_correct"],
                     cell["mean_wrong"], cell["n_wrong"],
                     ("p=%.4f %s" % (cell["mannwhitney_p"], cell["direction"]))
                     if "mannwhitney_p" in cell else ""))

        figure_method_comparison(results, chosen, key)
        del model, grad_model
        tf.keras.backend.clear_session()

    C.apply_style()
    # The grid shows a readable handful per category; the statistics above used all of them.
    fig_chosen = [chosen[i] for i in fig_idx]
    fig_results = dict(results)
    fig_results["_raw_display"] = disp_raw[fig_idx]
    for k in keys:
        fig_results[k] = dict(results[k])
        fig_results[k]["images"] = [results[k]["images"][i] for i in fig_idx]
    figure_gradcam_grid(fig_results, fig_chosen, keys)

    # The heatmaps themselves are bulky; keep them in an npz and write a JSON that carries
    # only the numbers the paper quotes.
    np.savez_compressed(
        os.path.join(C.PROBS_DIR, "xai_maps.npz"),
        display=disp_raw,
        **{"%s_gradcam_%d" % (k, j): np.array(results[k]["images"][j]["gradcam"])
           for k in keys for j in range(len(chosen))})

    slim = {"_selected": chosen, "_settings": results["_settings"]}
    for key in keys:
        e = dict(results[key])
        e["images"] = [{kk: vv for kk, vv in rec.items()
                        if kk not in ("gradcam", "lime", "shap")}
                       for rec in e["images"]]
        slim[key] = e
    C.save_json(slim, "xai.json")
    print("\n[done] step 4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
