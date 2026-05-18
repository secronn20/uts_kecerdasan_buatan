"""
ann.py
======
Implementasi Artificial Neural Network (ANN) menggunakan Keras.
Arsitektur: Input → Dense(128) → BN → Dropout → Dense(64) → BN → Dropout → Dense(1)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks


def build_model(input_dim: int) -> keras.Model:
    """Bangun arsitektur ANN."""
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='linear'),
    ], name='ANN_Solar')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='mse',
        metrics=['mae']
    )
    return model


def train(X_train: np.ndarray, y_train: np.ndarray,
          X_val: np.ndarray, y_val: np.ndarray,
          epochs: int = 60, batch_size: int = 64,
          save_dir: str = 'models') -> keras.Model:
    """Latih ANN dan simpan model ke disk."""
    os.makedirs(save_dir, exist_ok=True)

    model = build_model(X_train.shape[1])
    model.summary()

    cb = [
        callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb,
        verbose=1
    )

    save_path = os.path.join(save_dir, 'ann_model.keras')
    model.save(save_path)
    print(f"[ANN] Model disimpan → {save_path}")
    return model, history


def predict(model: keras.Model, X: np.ndarray) -> np.ndarray:
    return model.predict(X, verbose=0).ravel()


def load(save_dir: str = 'models') -> keras.Model:
    path = os.path.join(save_dir, 'ann_model.keras')
    return keras.models.load_model(path)
