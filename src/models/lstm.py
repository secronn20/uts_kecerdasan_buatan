"""
lstm.py
=======
Implementasi LSTM (Long Short-Term Memory) untuk prediksi time series
menggunakan Keras. Input: sequence window → Output: satu nilai AC_POWER.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks


def build_model(window_size: int, n_features: int) -> keras.Model:
    """Bangun arsitektur LSTM Bidirectional."""
    model = keras.Sequential([
        layers.Input(shape=(window_size, n_features)),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.Dropout(0.3),
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='linear'),
    ], name='LSTM_Solar')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss='mse',
        metrics=['mae']
    )
    return model


def train(X_train: np.ndarray, y_train: np.ndarray,
          X_val: np.ndarray, y_val: np.ndarray,
          epochs: int = 60, batch_size: int = 32,
          save_dir: str = 'models') -> keras.Model:
    """Latih LSTM dan simpan model ke disk."""
    os.makedirs(save_dir, exist_ok=True)

    window_size = X_train.shape[1]
    n_features  = X_train.shape[2]
    model = build_model(window_size, n_features)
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

    save_path = os.path.join(save_dir, 'lstm_model.keras')
    model.save(save_path)
    print(f"[LSTM] Model disimpan → {save_path}")
    return model, history


def predict(model: keras.Model, X: np.ndarray) -> np.ndarray:
    return model.predict(X, verbose=0).ravel()


def load(save_dir: str = 'models') -> keras.Model:
    path = os.path.join(save_dir, 'lstm_model.keras')
    return keras.models.load_model(path)
