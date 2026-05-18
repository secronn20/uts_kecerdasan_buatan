"""
preprocessing.py
================
Modul untuk memuat dan memproses dataset Solar Power Generation.
Menangani konversi datetime, aggregasi multi-inverter, feature engineering,
normalisasi, dan pembuatan sequence LSTM.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# ─────────────────────────────────────────────
# Konstanta
# ─────────────────────────────────────────────
FEATURE_COLS = [
    'DC_POWER', 'hour', 'minute', 'day_of_week',
    'day', 'month', 'time_of_day',
    'dc_power_lag1', 'dc_power_lag2', 'ac_power_lag1'
]
TARGET_COL = 'AC_POWER'
WINDOW_SIZE = 24   # jumlah timestep untuk LSTM (24 × 15 menit = 6 jam)


# ─────────────────────────────────────────────
# Fungsi Utama
# ─────────────────────────────────────────────

def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """
    Muat dataset mentah, lakukan preprocessing lengkap, dan kembalikan
    DataFrame yang sudah bersih dan ter-agregasi per timestamp.
    """
    df = pd.read_csv(filepath)

    # 1. Konversi kolom waktu ke datetime
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], format='%d-%m-%Y %H:%M')

    # 2. Sort berdasarkan waktu (penting untuk time series)
    df = df.sort_values('DATE_TIME').reset_index(drop=True)

    # 3. Handle missing values
    df = df.ffill().bfill()

    # 4. Agregasi: jumlahkan semua inverter per timestamp
    agg = df.groupby('DATE_TIME').agg(
        DC_POWER=('DC_POWER', 'sum'),
        AC_POWER=('AC_POWER', 'sum'),
        DAILY_YIELD=('DAILY_YIELD', 'mean'),
        TOTAL_YIELD=('TOTAL_YIELD', 'mean'),
    ).reset_index()

    agg = agg.sort_values('DATE_TIME').reset_index(drop=True)

    # 5. Feature engineering dari datetime
    agg['hour']        = agg['DATE_TIME'].dt.hour
    agg['minute']      = agg['DATE_TIME'].dt.minute
    agg['day_of_week'] = agg['DATE_TIME'].dt.dayofweek
    agg['day']         = agg['DATE_TIME'].dt.day
    agg['month']       = agg['DATE_TIME'].dt.month
    agg['time_of_day'] = agg['hour'] + agg['minute'] / 60.0

    # 6. Lag features untuk konteks temporal
    agg['dc_power_lag1'] = agg['DC_POWER'].shift(1).fillna(0)
    agg['dc_power_lag2'] = agg['DC_POWER'].shift(2).fillna(0)
    agg['ac_power_lag1'] = agg['AC_POWER'].shift(1).fillna(0)

    return agg


def get_features_and_target(df: pd.DataFrame):
    """
    Ambil matriks fitur X dan vektor target y dari DataFrame.
    """
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)
    return X, y


def train_test_split_timeseries(X, y, test_size: float = 0.2):
    """
    Pisahkan data train/test TANPA shuffle untuk menjaga urutan waktu.
    """
    split = int(len(X) * (1 - test_size))
    return X[:split], X[split:], y[:split], y[split:]


def normalize(X_train, X_test, y_train, y_test, save_dir: str = 'models'):
    """
    Normalisasi fitur dan target menggunakan MinMaxScaler.
    Scaler di-fit hanya pada data training lalu disimpan ke disk.
    """
    os.makedirs(save_dir, exist_ok=True)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_tr = scaler_X.fit_transform(X_train)
    X_te = scaler_X.transform(X_test)

    y_tr = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_te = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    # Simpan scaler
    with open(os.path.join(save_dir, 'scaler_X.pkl'), 'wb') as f:
        pickle.dump(scaler_X, f)
    with open(os.path.join(save_dir, 'scaler_y.pkl'), 'wb') as f:
        pickle.dump(scaler_y, f)

    return X_tr, X_te, y_tr, y_te, scaler_X, scaler_y


def create_lstm_sequences(X, y, window_size: int = WINDOW_SIZE):
    """
    Buat sliding-window sequences untuk input LSTM.
    Output: X_seq shape (samples, window_size, features), y_seq shape (samples,)
    """
    Xs, ys = [], []
    for i in range(len(X) - window_size):
        Xs.append(X[i: i + window_size])
        ys.append(y[i + window_size])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def load_scalers(model_dir: str = 'models'):
    """Muat scaler yang sudah disimpan."""
    with open(os.path.join(model_dir, 'scaler_X.pkl'), 'rb') as f:
        scaler_X = pickle.load(f)
    with open(os.path.join(model_dir, 'scaler_y.pkl'), 'rb') as f:
        scaler_y = pickle.load(f)
    return scaler_X, scaler_y
