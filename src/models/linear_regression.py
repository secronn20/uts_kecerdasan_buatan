"""
linear_regression.py
====================
Implementasi Linear Regression menggunakan scikit-learn.
"""

import os
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train(X_train: np.ndarray, y_train: np.ndarray, save_dir: str = 'models') -> LinearRegression:
    """Latih model Linear Regression dan simpan ke disk."""
    os.makedirs(save_dir, exist_ok=True)

    model = LinearRegression()
    model.fit(X_train, y_train)

    path = os.path.join(save_dir, 'linear_regression.pkl')
    with open(path, 'wb') as f:
        pickle.dump(model, f)

    print(f"[Linear Regression] Model disimpan → {path}")
    return model


def predict(model: LinearRegression, X: np.ndarray) -> np.ndarray:
    """Buat prediksi menggunakan model yang sudah dilatih."""
    return model.predict(X)


def load(save_dir: str = 'models') -> LinearRegression:
    """Muat model dari disk."""
    path = os.path.join(save_dir, 'linear_regression.pkl')
    with open(path, 'rb') as f:
        model = pickle.load(f)
    return model
