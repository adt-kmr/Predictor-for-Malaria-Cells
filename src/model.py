import tensorflow as tf
from tensorflow.keras import layers, models

def build_custom_cnn(input_shape=(64, 64, 3)):
    """
    Build custom CNN for Malaria Cell Classification
    Follows Rubric 3 Architecture requirements.
    Contains Dropout layers to support MC Dropout Uncertainty Estimation.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    
    # Conv Block 1
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv_1')(inputs)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.MaxPooling2D((2, 2), name='pool_1')(x)
    x = layers.Dropout(0.2, name='drop_1')(x)
    
    # Conv Block 2
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv_2')(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool_2')(x)
    x = layers.Dropout(0.2, name='drop_2')(x)
    
    # Conv Block 3
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv_3')(x)
    x = layers.BatchNormalization(name='bn_3')(x)
    x = layers.MaxPooling2D((2, 2), name='pool_3')(x)
    x = layers.Dropout(0.2, name='drop_3')(x)
    
    # GlobalAveragePooling2D (required for Grad-CAM)
    x = layers.GlobalAveragePooling2D(name='gap_layer')(x)
    
    # Dense Layers
    x = layers.Dense(256, activation='relu', name='dense_1')(x)
    x = layers.Dropout(0.4, name='drop_4')(x)
    
    x = layers.Dense(128, activation='relu', name='dense_2')(x)
    x = layers.Dropout(0.4, name='drop_5')(x)
    
    # Output class -> 1 unit sigmoid for Binary Classification
    outputs = layers.Dense(1, activation='sigmoid', name='classifier')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name='Custom_Malaria_CNN')
    return model

if __name__ == "__main__":
    model = build_custom_cnn()
    model.summary()
