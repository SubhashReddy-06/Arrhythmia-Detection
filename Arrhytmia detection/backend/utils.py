import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(data_path, target_length=1000, num_leads=12):
    """
    Load ECG data from CSV
    """
    try:
        df = pd.read_csv(data_path)

        lead_columns = [col for col in df.columns if 'lead' in col.lower()][:num_leads]
        label_column = 'label' if 'label' in df.columns else df.columns[-1]

        X, y = [], []

        for _, row in df.iterrows():
            signal = row[lead_columns].values
            label = row[label_column]

            processed_signal = preprocess_ecg_signal(signal, target_length)
            X.append(processed_signal)
            y.append(label)

        X = np.array(X)
        y = np.array(y)

        return X, y

    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None


def preprocess_ecg_signal(signal, target_length=1000):
    """
    Preprocess single ECG signal
    """
    signal = np.array(signal).flatten()

    if len(signal) != target_length:
        signal = resample(signal, target_length)

    signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

    return signal.astype(np.float32)


def preprocess_batch_signals(signals, target_length=1000):
    """
    Preprocess batch ECG signals
    """
    n_samples, seq_len, n_leads = signals.shape
    processed = np.zeros((n_samples, target_length, n_leads), dtype=np.float32)

    for i in range(n_samples):
        for j in range(n_leads):
            processed[i, :, j] = preprocess_ecg_signal(signals[i, :, j], target_length)

    return processed


def normalize_signals(X):
    """
    Normalize each ECG sample independently
    """
    X_norm = np.zeros_like(X, dtype=np.float32)

    for i in range(X.shape[0]):
        mean = np.mean(X[i], axis=0)
        std = np.std(X[i], axis=0) + 1e-8
        X_norm[i] = (X[i] - mean) / std

    return X_norm


def generate_ecg_pattern(label, seq_length):
    """
    Generate ECG-like waveform for each class
    """
    t = np.linspace(0, 10, seq_length)

    if label == 0:
        # Normal rhythm
        signal = np.sin(2 * np.pi * 1.0 * t)

    elif label == 1:
        # Tachycardia
        signal = np.sin(2 * np.pi * 2.0 * t)

    elif label == 2:
        # Bradycardia
        signal = np.sin(2 * np.pi * 0.5 * t)

    elif label == 3:
        # Arrhythmia with heavy noise
        signal = np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.random.randn(seq_length)

    elif label == 4:
        # Irregular spikes
        signal = np.sin(2 * np.pi * 1.0 * t)
        spikes = np.random.choice(seq_length, size=20, replace=False)
        signal[spikes] += np.random.uniform(1.5, 2.5, size=20)

    else:
        signal = np.sin(2 * np.pi * 1.0 * t)

    signal += 0.05 * np.random.randn(seq_length)

    return signal


def create_synthetic_data(n_samples=3000, seq_length=1000, n_leads=12, n_classes=5):
    """
    Create synthetic ECG data with class-dependent patterns
    """
    X = np.zeros((n_samples, seq_length, n_leads), dtype=np.float32)
    y = np.zeros((n_samples, n_classes), dtype=np.float32)

    for i in range(n_samples):
        label = np.random.randint(0, n_classes)

        for lead in range(n_leads):
            base_signal = generate_ecg_pattern(label, seq_length)

            # Slight variation per lead
            lead_noise = 0.02 * np.random.randn(seq_length)
            X[i, :, lead] = base_signal + lead_noise

        y[i, label] = 1

    X = normalize_signals(X)

    return X, y


def split_data(X, y, test_size=0.2, val_size=0.1, random_state=42):
    """
    Split into train/validation/test
    """

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=np.argmax(y, axis=1)
    )

    val_ratio = val_size / (1 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        random_state=random_state,
        stratify=np.argmax(y_temp, axis=1)
    )

    return (X_train, X_val, X_test), (y_train, y_val, y_test)