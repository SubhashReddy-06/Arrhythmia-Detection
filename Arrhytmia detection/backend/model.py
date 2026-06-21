import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, LSTM, Dense, Dropout, BatchNormalization,
    Bidirectional, Input
)
from tensorflow.keras.optimizers import Adam


def create_cnn_lstm_model(input_shape=(1000, 12), num_classes=5):
    """
    Full CNN-LSTM model for arrhythmia detection
    """

    model = Sequential([
        Input(shape=input_shape),

        # CNN Feature Extraction
        Conv1D(64, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(64, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),

        Conv1D(128, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),
        Dropout(0.3),

        Conv1D(256, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),
        Dropout(0.3),

        # Temporal Learning
        Bidirectional(LSTM(128, return_sequences=True, dropout=0.2)),
        Dropout(0.3),
        Bidirectional(LSTM(64, return_sequences=False, dropout=0.2)),
        Dropout(0.3),

        # Dense Classification
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),

        Dense(128, activation='relu'),
        Dropout(0.3),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name='accuracy'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )

    return model


def create_simplified_model(input_shape=(1000, 12), num_classes=5):
    """
    Lightweight CNN-LSTM model
    """

    model = Sequential([
        Input(shape=input_shape),

        Conv1D(32, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(64, kernel_size=11, activation='relu', padding='same'),
        Dropout(0.2),

        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.2),
        Bidirectional(LSTM(32, return_sequences=False)),
        Dropout(0.2),

        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name='accuracy'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )

    return model


ARRHYTHMIA_CLASSES = {
    0: 'Normal Sinus Rhythm (N)',
    1: 'Atrial Fibrillation (AF)',
    2: 'Supraventricular Tachycardia (SVT)',
    3: 'Ventricular Tachycardia (VT)',
    4: 'Bradycardia (BR)'
}


def get_arrhythmia_name(class_idx):
    return ARRHYTHMIA_CLASSES.get(class_idx, 'Unknown')


def create_autoencoder_model(input_shape=(1000, 12)):
    """
    Autoencoder for anomaly detection in ECG signals
    """
    from tensorflow.keras.layers import Reshape, Flatten

    model = Sequential([
        Input(shape=input_shape),

        # Encoder
        Conv1D(64, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(32, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),

        # Bottleneck
        Conv1D(16, kernel_size=11, activation='relu', padding='same'),

        # Decoder
        Conv1D(32, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(64, kernel_size=11, activation='relu', padding='same'),
        BatchNormalization(),

        Conv1D(12, kernel_size=11, activation='linear', padding='same')  # Reconstruct 12 leads
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    return model


def detect_anomaly(ecg_signal, autoencoder_model, threshold=0.1):
    """
    Detect anomalies in ECG signal using reconstruction error
    """
    reconstructed = autoencoder_model.predict(ecg_signal[np.newaxis, ...], verbose=0)
    mse = np.mean((ecg_signal - reconstructed[0]) ** 2)
    return mse > threshold, mse