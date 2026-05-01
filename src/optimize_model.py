import tensorflow as tf
import os

def optimize_model(model_path='models/best_model.h5', output_path='models/model_quantized.tflite'):
    """
    Apply TFLite post-training quantization.
    Requires Rubric 3 model to be trained and saved first.
    """
    if not os.path.exists(model_path):
        print(f"Error: Base model {model_path} doesn't exist yet. Train the model first.")
        return
        
    print(f"Loading {model_path} for quantization...")
    model = tf.keras.models.load_model(model_path)
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    print("Converting model to TFLite (8-bit quantized)...")
    tflite_model = converter.convert()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
        
    print(f"Quantized model saved to {output_path}")
    
    orig_size = os.path.getsize(model_path) / 1e6
    quant_size = os.path.getsize(output_path) / 1e6
    reduction = (1 - quant_size / orig_size) * 100
    
    print("\nModel Comparison:")
    print(f"Original .h5 size:      {orig_size:.2f} MB")
    print(f"Quantized .tflite size: {quant_size:.2f} MB")
    print(f"Size reduction:         {reduction:.1f}%")

if __name__ == "__main__":
    optimize_model()
