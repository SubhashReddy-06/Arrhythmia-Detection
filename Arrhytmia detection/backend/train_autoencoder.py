import numpy as np
import tensorflow as tf
from tensorflow.keras.models import save_model
from model import create_autoencoder_model
from utils import create_synthetic_data
import os

def train_autoencoder_model():
    """
    Train the autoencoder for anomaly detection
    """
    print("=" * 60)
    print("Training Autoencoder for Anomaly Detection")
    print("=" * 60)

    # Create model
    autoencoder = create_autoencoder_model()

    # Generate training data (only normal ECG for reconstruction training)
    print("Generating synthetic normal ECG data...")
    X_train, y_train, _, _ = create_synthetic_data(
        n_samples=5000,
        seq_length=1000,
        n_leads=12,
        n_classes=5
    )

    # Filter only normal samples (class 0)
    normal_indices = np.where(np.argmax(y_train, axis=1) == 0)[0]
    X_normal = X_train[normal_indices]

    print(f"Training on {len(X_normal)} normal ECG samples")

    # Train autoencoder
    print("Training autoencoder...")
    history = autoencoder.fit(
        X_normal, X_normal,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    # Save model
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, 'autoencoder_model.h5')
    save_model(autoencoder, model_path)
    print(f"✓ Autoencoder model saved to {model_path}")

    # Save training history
    history_path = os.path.join(models_dir, 'autoencoder_history.json')
    with open(history_path, 'w') as f:
        import json
        json.dump(history.history, f, indent=2)
    print(f"✓ Training history saved to {history_path}")

    print("Autoencoder training completed!")
    return autoencoder

if __name__ == '__main__':
    # Set seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    train_autoencoder_model()