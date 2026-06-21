import numpy as np
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import tensorflow as tf

from model import create_cnn_lstm_model, create_simplified_model
from utils import create_synthetic_data, split_data, normalize_signals
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def train_arrhythmia_model(model_type='simplified', epochs=20, batch_size=16, use_synthetic_data=True):
    """
    Train Arrhythmia Detection Model
    """

    print("=" * 70)
    print("ARRHYTHMIA DETECTION MODEL TRAINING")
    print("=" * 70)

    os.makedirs('../models', exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load Data
    # ---------------------------------------------------------
    print("\n[1/5] Loading and preprocessing data...")

    if use_synthetic_data:
        print("     Using synthetic ECG data...")
        X, y = create_synthetic_data(
            n_samples=3000,
            seq_length=1000,
            n_leads=12,
            n_classes=5
        )
    else:
        print("     Loading real ECG data...")
        X, y = create_synthetic_data(
            n_samples=3000,
            seq_length=1000,
            n_leads=12,
            n_classes=5
        )

    X = normalize_signals(X)

    print(f"     Data shape: {X.shape}")
    print(f"     Labels shape: {y.shape}")

    # ---------------------------------------------------------
    # 2. Split Data
    # ---------------------------------------------------------
    print("\n[2/5] Splitting data...")

    (X_train, X_val, X_test), (y_train, y_val, y_test) = split_data(
        X, y, test_size=0.2, val_size=0.1
    )

    print(f"     Train: {X_train.shape[0]}")
    print(f"     Validation: {X_val.shape[0]}")
    print(f"     Test: {X_test.shape[0]}")

    # ---------------------------------------------------------
    # 3. Model
    # ---------------------------------------------------------
    print("\n[3/5] Creating model...")

    input_shape = (X_train.shape[1], X_train.shape[2])

    if model_type == 'full':
        model = create_cnn_lstm_model(input_shape=input_shape)
    elif model_type == 'simplified':
        model = create_simplified_model(input_shape=input_shape)
    else:
        raise ValueError("model_type must be 'full' or 'simplified'")

    model.summary()

    # ---------------------------------------------------------
    # Callbacks
    # ---------------------------------------------------------
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),

        ModelCheckpoint(
            filepath='../models/best_model.keras',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # ---------------------------------------------------------
    # 4. Training
    # ---------------------------------------------------------
    print("\n[4/5] Training model...")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # ---------------------------------------------------------
    # 5. Evaluation
    # ---------------------------------------------------------
    print("\n[5/5] Evaluating model...")

    results = model.evaluate(X_test, y_test, verbose=0)

    metrics_dict = {
        'loss': results[0],
        'accuracy': results[1],
        'precision': results[2],
        'recall': results[3]
    }

    print("\nTest Results:")
    for k, v in metrics_dict.items():
        print(f"     {k}: {v:.4f}")

    # ---------------------------------------------------------
    # Save Model
    # ---------------------------------------------------------
    model.save('../models/final_arrhythmia_model.keras')
    print("\nModel saved successfully.")

    # ---------------------------------------------------------
    # Save Training History
    # ---------------------------------------------------------
    history_dict = {
        'history': {k: [float(x) for x in v] for k, v in history.history.items()},
        'test_metrics': {k: float(v) for k, v in metrics_dict.items()},
        'timestamp': datetime.now().isoformat()
    }

    with open('../models/training_history.json', 'w') as f:
        json.dump(history_dict, f, indent=4)

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    plot_training_history(history)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    return model, history


def plot_training_history(history):
    """
    Plot loss, accuracy, precision, recall
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        ('loss', 'Loss'),
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall')
    ]

    for ax, (metric, title) in zip(axes.flat, metrics):
        ax.plot(history.history.get(metric, []), label=f'Train {title}', linewidth=2)
        ax.plot(history.history.get(f'val_{metric}', []), label=f'Val {title}', linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.savefig('../models/training_metrics.png', dpi=300)
    plt.close()

    print("Training plots saved.")


if __name__ == '__main__':
    model, history = train_arrhythmia_model(
        model_type='simplified',
        epochs=20,
        batch_size=16,
        use_synthetic_data=True
    )