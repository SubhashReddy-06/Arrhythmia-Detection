import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from model import get_arrhythmia_name
from utils import normalize_signals


MODEL_PATH = "../models/best_model.keras"


def load_trained_model():
    """
    Load trained arrhythmia model
    """
    try:
        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def predict_arrhythmia(ecg_signal, model):
    """
    Predict arrhythmia class from ECG signal

    Args:
        ecg_signal: numpy array of shape (1000, 12)
        model: trained keras model

    Returns:
        prediction dictionary
    """

    # Validate input shape
    if ecg_signal.shape != (1000, 12):
        raise ValueError(f"Expected ECG shape (1000,12), got {ecg_signal.shape}")

    # Add batch dimension → (1,1000,12)
    ecg_signal = np.expand_dims(ecg_signal, axis=0)

    # Normalize
    ecg_signal = normalize_signals(ecg_signal)

    # Predict
    prediction_probs = model.predict(ecg_signal, verbose=0)[0]

    predicted_class = np.argmax(prediction_probs)
    confidence = float(prediction_probs[predicted_class])

    result = {
        "predicted_class": int(predicted_class),
        "arrhythmia_name": get_arrhythmia_name(predicted_class),
        "confidence": confidence,
        "all_probabilities": prediction_probs.tolist()
    }

    return result


def generate_sample_ecg():
    """
    Generate a sample ECG signal for testing
    Shape: (1000, 12)
    """
    signal = np.random.randn(1000, 12).astype(np.float32)
    return signal


if __name__ == "__main__":
    print("=" * 60)
    print("ARRHYTHMIA PREDICTION")
    print("=" * 60)

    # Load model
    model = load_trained_model()

    if model is not None:
        # Generate test ECG signal
        sample_ecg = generate_sample_ecg()

        # Predict
        result = predict_arrhythmia(sample_ecg, model)

        print("\nPrediction Result:")
        print(f"Predicted Class : {result['predicted_class']}")
        print(f"Arrhythmia Type : {result['arrhythmia_name']}")
        print(f"Confidence      : {result['confidence']:.4f}")

        print("\nClass Probabilities:")
        for i, prob in enumerate(result["all_probabilities"]):
            print(f"  {get_arrhythmia_name(i):35s}: {prob:.4f}")