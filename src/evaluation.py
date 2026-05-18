"""
evaluation.py
=============
Modul evaluasi model: MAE, RMSE, R² + tabel perbandingan.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = '') -> dict:
    """
    Hitung MAE, RMSE, dan R² untuk satu model.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    result = {
        'Model': model_name,
        'MAE':   round(float(mae),  4),
        'RMSE':  round(float(rmse), 4),
        'R2':    round(float(r2),   4),
    }
    return result


def build_comparison_table(results: list) -> pd.DataFrame:
    """
    Buat DataFrame tabel perbandingan dari list hasil evaluasi.
    """
    df = pd.DataFrame(results)
    df = df.sort_values('RMSE').reset_index(drop=True)
    df.index += 1
    return df


def print_comparison_table(df: pd.DataFrame):
    """Tampilkan tabel perbandingan di konsol."""
    print("\n" + "=" * 60)
    print("       TABEL PERBANDINGAN PERFORMA MODEL")
    print("=" * 60)
    print(df.to_string(index=True))
    print("=" * 60 + "\n")
