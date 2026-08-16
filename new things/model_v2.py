"""
Custom CNN v2 for Malaria Cell Classification (plan.md Tier 1, candidate #1).

Extends the winning recipe in src/model.py rather than fighting the ImageNet
domain-transfer problem that capped every ResNet50 variant at 65-81% accuracy.

What changes vs v1 (src/model.py):
  - 4 conv stages instead of 3, with a wider final stage (32 -> 64 -> 128 -> 256).
  - Each stage is a pre-activation residual block (two 3x3 convs + identity/projection
    shortcut), so gradients reach the early layers cleanly at this extra depth.
  - Squeeze-and-Excitation channel attention after each residual block. The diagnostic
    signal here is fine-grained stain texture (purple chromatin dots/rings), so letting
    the network reweight channels that respond to those textures is cheap and targeted.
  - Trained from scratch, no ImageNet weights, at the native 64x64 the v1 CNN used.

What deliberately stays the same:
  - GlobalAveragePooling2D straight off the last conv stage, so Grad-CAM works with the
    existing XAI pipeline (src/gradcam.py) with no changes.
  - Dropout layers throughout, so MC-Dropout uncertainty estimation (src/mc_dropout.py)
    still has stochastic layers to sample from.
  - Single sigmoid output for binary classification.
"""
import tensorflow as tf
from tensorflow.keras import layers, models

# Grad-CAM target: the last spatial feature map GAP actually pools. This is the SE
# output rather than the raw conv, so the heatmap reflects the residual shortcut and
# the channel attention too -- targeting `stage4_conv_b` would drop both. Kept as a
# module constant so the evaluation/XAI code never has to hardcode a guess.
LAST_CONV_LAYER = "stage4_se_scale"


def _se_block(x, reduction=8, name="se"):
    """Squeeze-and-Excitation channel attention (Hu et al., 2018)."""
    filters = x.shape[-1]
    s = layers.GlobalAveragePooling2D(name=f"{name}_squeeze")(x)
    s = layers.Dense(max(filters // reduction, 4), activation="relu", name=f"{name}_fc1")(s)
    s = layers.Dense(filters, activation="sigmoid", name=f"{name}_fc2")(s)
    s = layers.Reshape((1, 1, filters), name=f"{name}_reshape")(s)
    return layers.Multiply(name=f"{name}_scale")([x, s])


def _residual_block(x, filters, name="stage"):
    """Two 3x3 convs with a shortcut. Projects the shortcut when the width changes."""
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), padding="same", name=f"{name}_proj")(x)
        shortcut = layers.BatchNormalization(name=f"{name}_proj_bn")(shortcut)

    x = layers.Conv2D(filters, (3, 3), padding="same", name=f"{name}_conv_a")(x)
    x = layers.BatchNormalization(name=f"{name}_bn_a")(x)
    x = layers.Activation("relu", name=f"{name}_relu_a")(x)

    x = layers.Conv2D(filters, (3, 3), padding="same", name=f"{name}_conv_b")(x)
    x = layers.BatchNormalization(name=f"{name}_bn_b")(x)

    x = layers.Add(name=f"{name}_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name}_relu_out")(x)
    return x


def build_custom_cnn_v2(input_shape=(64, 64, 3), dropout_conv=(0.2, 0.2, 0.3, 0.3),
                        dropout_dense=0.4, se_reduction=8):
    """
    Build Custom CNN v2.

    Args:
        input_shape: input tensor shape; 64x64x3 matches the v1 CNN and the dataset's
            native patch scale (upsampling only blurs the chromatin texture).
        dropout_conv: per-stage spatial dropout rates, low->high with depth.
        dropout_dense: dropout on the two dense layers; also the main knob for
            MC-Dropout uncertainty spread.
        se_reduction: bottleneck ratio for the squeeze-and-excitation blocks.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Stem: cheap 3x3 to lift the 3 RGB channels into feature space before the
    # first residual block, so the block's shortcut is not projecting from raw pixels.
    x = layers.Conv2D(32, (3, 3), padding="same", name="stem_conv")(inputs)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    for i, (filters, rate) in enumerate(zip((32, 64, 128, 256), dropout_conv), start=1):
        stage = f"stage{i}"
        x = _residual_block(x, filters, name=stage)
        x = _se_block(x, reduction=se_reduction, name=f"{stage}_se")
        x = layers.MaxPooling2D((2, 2), name=f"{stage}_pool")(x)
        x = layers.Dropout(rate, name=f"{stage}_drop")(x)

    # GAP directly on the last conv stage -> Grad-CAM parity with the v1 pipeline.
    x = layers.GlobalAveragePooling2D(name="gap_layer")(x)

    x = layers.Dense(256, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout_dense, name="drop_dense_1")(x)

    x = layers.Dense(128, activation="relu", name="dense_2")(x)
    x = layers.Dropout(dropout_dense, name="drop_dense_2")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="classifier")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="Custom_Malaria_CNN_v2")


if __name__ == "__main__":
    model = build_custom_cnn_v2()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")
    print(f"Grad-CAM target layer: {LAST_CONV_LAYER}")
    print(f"Layer exists: {any(l.name == LAST_CONV_LAYER for l in model.layers)}")
