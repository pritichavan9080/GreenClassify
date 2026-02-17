import h5py
import tensorflow as tf
from tensorflow.keras.models import load_model, save_model

# Path to the model
MODEL_PATH = "models/vegetable_model.h5"
FIXED_MODEL_PATH = "models/vegetable_model_fixed.h5"

def fix_model():
    try:
        # Load the model
        model = load_model(MODEL_PATH, compile=False)

        # Create a new Sequential model
        new_model = tf.keras.Sequential()

        # Iterate through layers and rebuild them
        for layer in model.layers:
            layer_config = layer.get_config()

            # Remove 'quantization_config' if it exists
            if 'quantization_config' in layer_config:
                print(f"Removing 'quantization_config' from layer: {layer.name}")
                del layer_config['quantization_config']

            # Attempt to recreate the layer
            try:
                new_layer = layer.__class__.from_config(layer_config)
                new_model.add(new_layer)
            except Exception as e:
                print(f"Error recreating layer {layer.name}: {e}")
                raise

        # Compile the new model (optional, depending on your use case)
        new_model.compile(optimizer=model.optimizer, loss=model.loss, metrics=model.metrics)

        # Save the fixed model
        save_model(new_model, FIXED_MODEL_PATH)
        print(f"Model fixed and saved to {FIXED_MODEL_PATH}")
    except Exception as e:
        print(f"Error fixing the model: {e}")

if __name__ == "__main__":
    fix_model()