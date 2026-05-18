"""
visualization.py
================
Modul untuk membuat semua grafik dan visualisasi proyek.
Menyimpan gambar ke folder static/images/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

OUTPUT_DIR = os.path.join('static', 'images')


def _ensure_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_timeseries(df: pd.DataFrame, save_path: str = None):
    """Grafik time series produksi energi (DC & AC Power)."""
    _ensure_dir()
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), facecolor='#0d0d0d')
    fig.suptitle('Time Series Produksi Energi Surya', color='white', fontsize=16, fontweight='bold')

    for ax, col, color in zip(axes, ['DC_POWER', 'AC_POWER'], ['#ff4444', '#ff8c00']):
        ax.plot(df['DATE_TIME'], df[col], color=color, linewidth=0.8, alpha=0.85)
        ax.set_ylabel(col, color='white', fontsize=11)
        ax.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        ax.spines[:].set_color('#333')
        ax.grid(True, color='#333', linestyle='--', alpha=0.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, 'timeseries.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    return path


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    """Heatmap korelasi antar fitur numerik."""
    _ensure_dir()
    cols = ['DC_POWER', 'AC_POWER', 'DAILY_YIELD', 'hour', 'time_of_day',
            'dc_power_lag1', 'ac_power_lag1']
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#0d0d0d')
    sns.heatmap(
        corr, annot=True, fmt='.2f', cmap='RdYlBu_r',
        linewidths=0.5, linecolor='#222',
        ax=ax, annot_kws={'size': 9, 'color': 'white'},
        cbar_kws={'shrink': 0.8}
    )
    ax.set_facecolor('#1a1a1a')
    ax.set_title('Korelasi Antar Fitur', color='white', fontsize=14, pad=15)
    ax.tick_params(colors='white')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', color='white')
    plt.setp(ax.yaxis.get_majorticklabels(), color='white')

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, 'heatmap.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    return path


def plot_predictions_comparison(y_true, predictions_dict: dict, save_path: str = None):
    """
    Grafik perbandingan prediksi semua model vs nilai aktual.
    predictions_dict = {'Model Name': y_pred_array, ...}
    """
    _ensure_dir()
    n = min(300, len(y_true))   # tampilkan 300 titik pertama agar grafik bersih
    colors = ['#ff4444', '#ff8c00', '#00e5ff', '#39ff14', '#da70d6']

    fig, ax = plt.subplots(figsize=(16, 6), facecolor='#0d0d0d')
    ax.set_facecolor('#1a1a1a')
    ax.plot(y_true[:n], color='white', linewidth=1.2, label='Aktual', zorder=5)

    for (name, y_pred), color in zip(predictions_dict.items(), colors):
        ax.plot(y_pred[:n], color=color, linewidth=1, alpha=0.75, label=name, linestyle='--')

    ax.set_title('Perbandingan Prediksi Model vs Aktual', color='white', fontsize=14, pad=12)
    ax.set_xlabel('Timestep', color='white')
    ax.set_ylabel('AC Power (W)', color='white')
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#333')
    ax.grid(True, color='#333', linestyle='--', alpha=0.4)
    ax.legend(facecolor='#1a1a1a', edgecolor='#555', labelcolor='white', fontsize=9)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, 'comparison.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    return path


def plot_kmeans_clusters(X_2d, labels, centers_2d=None, save_path: str = None):
    """Visualisasi hasil K-Means clustering (2D PCA projection)."""
    _ensure_dir()
    colors_palette = ['#ff4444', '#00e5ff', '#39ff14', '#ff8c00', '#da70d6']

    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0d0d0d')
    ax.set_facecolor('#1a1a1a')

    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        mask = labels == lbl
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=colors_palette[lbl % len(colors_palette)],
                   alpha=0.5, s=10, label=f'Cluster {lbl}')

    if centers_2d is not None:
        ax.scatter(centers_2d[:, 0], centers_2d[:, 1],
                   c='white', marker='X', s=120, zorder=10, label='Centroid')

    ax.set_title('K-Means Clustering - Pola Produksi Energi', color='white', fontsize=13)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#333')
    ax.legend(facecolor='#1a1a1a', edgecolor='#555', labelcolor='white')

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, 'kmeans.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    return path


def plot_metrics_bar(comparison_df, save_path: str = None):
    """Diagram batang perbandingan MAE, RMSE, R² semua model."""
    _ensure_dir()
    models = comparison_df['Model'].tolist()
    metrics = ['MAE', 'RMSE', 'R2']
    colors = ['#ff4444', '#ff8c00', '#00e5ff']
    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6), facecolor='#0d0d0d')
    ax.set_facecolor('#1a1a1a')

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = comparison_df[metric].tolist()
        bars = ax.bar(x + i * width, vals, width, label=metric, color=color, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7, color='white')

    ax.set_title('Perbandingan Metrik Evaluasi Model', color='white', fontsize=14, pad=12)
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=15, color='white', fontsize=9)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#333')
    ax.grid(True, axis='y', color='#333', linestyle='--', alpha=0.4)
    ax.legend(facecolor='#1a1a1a', edgecolor='#555', labelcolor='white')

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, 'metrics_bar.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    return path
