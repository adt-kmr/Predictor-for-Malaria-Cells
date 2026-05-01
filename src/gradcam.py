import tensorflow as tf
import numpy as np
import cv2

def generate_gradcam(model, image, last_conv_layer_name):
    """
    Generate Grad-CAM heatmap for a given image and model.
    """
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(image)
        # Binary classification (ensure preds is single value per image)
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output.numpy()[0]
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[-1]):
        last_conv_layer_output[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(last_conv_layer_output, axis=-1)
    
    # ReLU on heatmap
    heatmap = np.maximum(heatmap, 0)
    
    # Normalize between 0 and 1
    max_heat = np.max(heatmap)
    if max_heat != 0:
        heatmap /= max_heat
        
    return heatmap

def overlay_gradcam(image, heatmap, alpha=0.4):
    """
    Overlay heatmap on original image in RGB mode.
    image: uint8 numpy array (H,W,3) or float array standardized
    heatmap: float numpy array (H,W)
    """
    if image.max() <= 1.0:
        image = np.uint8(255 * image)
        
    heatmap = np.uint8(255 * heatmap)
    
    # Resize heatmap to match image size
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Apply JET colormap
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    # Convert from BGR to RGB
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Superimpose
    superimposed_img = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return superimposed_img
