import os
import sys
import json
import time
import random
import warnings
import numpy as np

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from sklearn.decomposition import PCA

from src.preprocessing import (
    load_and_preprocess,
    get_features_and_target,
    train_test_split_timeseries,
    normalize,
    create_lstm_sequences,
    WINDOW_SIZE
)

from src.evaluation import (
    evaluate_model,
    build_comparison_table,
    print_comparison_table
)

from src.visualization import (
    plot_timeseries,
    plot_correlation_heatmap,
    plot_predictions_comparison,
    plot_kmeans_clusters,
    plot_metrics_bar
)

from src.models import linear_regression as lr_mod
from src.models import ann as ann_mod
from src.models import lstm as lstm_mod
from src.models import kmeans as km_mod
from src.models import backpropagation as bp_mod

DATA_PATH = os.path.join(
    ROOT,
    'data',
    'Plant_1_Generation_Data.csv'
)

MODEL_DIR = os.path.join(ROOT, 'models')
STATIC_DIR = os.path.join(ROOT, 'static')
IMAGE_DIR = os.path.join(STATIC_DIR, 'images')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

os.chdir(ROOT)


def main():

    start_time = time.time()

    print("\n" + "=" * 60)
    print("SOLAR ENERGY PREDICTION TRAINING")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan:\n{DATA_PATH}"
        )

    print("\n[1] Load Dataset")

    df = load_and_preprocess(DATA_PATH)

    print(f"Shape : {df.shape}")
    print(f"Range : {df['DATE_TIME'].min()} -> {df['DATE_TIME'].max()}")

    print("\n[2] Visualisasi")

    plot_timeseries(df)
    plot_correlation_heatmap(df)

    print("\n[3] Feature Engineering")

    X, y = get_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split_timeseries(
        X,
        y,
        test_size=0.2
    )

    print(f"Train : {X_train.shape[0]}")
    print(f"Test  : {X_test.shape[0]}")

    print("\n[4] Normalisasi")

    X_tr, X_te, y_tr, y_te, scaler_X, scaler_y = normalize(
        X_train,
        X_test,
        y_train,
        y_test,
        save_dir=MODEL_DIR
    )

    val_split = int(len(X_tr) * 0.8)

    X_tr2 = X_tr[:val_split]
    X_val = X_tr[val_split:]

    y_tr2 = y_tr[:val_split]
    y_val = y_tr[val_split:]

    results = []
    all_preds = {}

    # =====================================================
    # Linear Regression
    # =====================================================

    print("\n" + "=" * 60)
    print("[1/5] Linear Regression")
    print("=" * 60)

    lr_model = lr_mod.train(
        X_tr,
        y_tr,
        save_dir=MODEL_DIR
    )

    lr_pred_scaled = lr_mod.predict(
        lr_model,
        X_te
    )

    lr_pred = scaler_y.inverse_transform(
        lr_pred_scaled.reshape(-1, 1)
    ).ravel()

    y_true = scaler_y.inverse_transform(
        y_te.reshape(-1, 1)
    ).ravel()

    lr_result = evaluate_model(
        y_true,
        lr_pred,
        'Linear Regression'
    )

    results.append(lr_result)
    all_preds['Linear Regression'] = lr_pred

    print(lr_result)

    # =====================================================
    # ANN
    # =====================================================

    print("\n" + "=" * 60)
    print("[2/5] ANN")
    print("=" * 60)

    ann_model, ann_history = ann_mod.train(
        X_tr2,
        y_tr2,
        X_val,
        y_val,
        epochs=50,
        batch_size=64,
        save_dir=MODEL_DIR
    )

    ann_pred_scaled = ann_mod.predict(
        ann_model,
        X_te
    )

    ann_pred = scaler_y.inverse_transform(
        ann_pred_scaled.reshape(-1, 1)
    ).ravel()

    ann_result = evaluate_model(
        y_true,
        ann_pred,
        'ANN'
    )

    results.append(ann_result)
    all_preds['ANN'] = ann_pred

    print(ann_result)

    # =====================================================
    # LSTM
    # =====================================================

    print("\n" + "=" * 60)
    print("[3/5] LSTM")
    print("=" * 60)

    X_seq_train, y_seq_train = create_lstm_sequences(
        X_tr,
        y_tr,
        WINDOW_SIZE
    )

    X_seq_test, y_seq_test = create_lstm_sequences(
        X_te,
        y_te,
        WINDOW_SIZE
    )

    val_seq = int(len(X_seq_train) * 0.8)

    lstm_model, lstm_history = lstm_mod.train(
        X_seq_train[:val_seq],
        y_seq_train[:val_seq],
        X_seq_train[val_seq:],
        y_seq_train[val_seq:],
        epochs=10,
        batch_size=128,
        save_dir=MODEL_DIR
    )

    lstm_pred_scaled = lstm_mod.predict(
        lstm_model,
        X_seq_test
    )

    lstm_pred = scaler_y.inverse_transform(
        lstm_pred_scaled.reshape(-1, 1)
    ).ravel()

    y_true_lstm = scaler_y.inverse_transform(
        y_seq_test.reshape(-1, 1)
    ).ravel()

    lstm_result = evaluate_model(
        y_true_lstm,
        lstm_pred,
        'LSTM'
    )

    results.append(lstm_result)
    all_preds['LSTM'] = lstm_pred

    print(lstm_result)

    # =====================================================
    # K-Means
    # =====================================================

    print("\n" + "=" * 60)
    print("[4/5] K-Means")
    print("=" * 60)

    km_model, km_labels, silhouette = km_mod.train(
        X_tr,
        n_clusters=4,
        save_dir=MODEL_DIR
    )

    km_result = {
    'Model': 'K-Means',
    'MAE': 0.0,
    'RMSE': 999999.0,
    'R2': round(float(silhouette), 4)
    }

    results.append(km_result)

    X_2d, _ = km_mod.get_pca_projection(X_tr)

    pca = PCA(
        n_components=2,
        random_state=SEED
    )

    pca.fit(X_tr)

    centers_2d = pca.transform(
        km_model.cluster_centers_
    )

    plot_kmeans_clusters(
        X_2d,
        km_labels,
        centers_2d
    )

    print(f"Silhouette : {silhouette:.4f}")

    # =====================================================
    # Backpropagation
    # =====================================================

    print("\n" + "=" * 60)
    print("[5/5] Backpropagation")
    print("=" * 60)

    bp_model = bp_mod.train(
        X_tr2,
        y_tr2,
        X_val,
        y_val,
        epochs=50,
        batch_size=64,
        save_dir=MODEL_DIR
    )

    bp_pred_scaled = bp_mod.predict(
        bp_model,
        X_te
    )

    bp_pred = scaler_y.inverse_transform(
        bp_pred_scaled.reshape(-1, 1)
    ).ravel()

    bp_result = evaluate_model(
        y_true,
        bp_pred,
        'Backpropagation'
    )

    results.append(bp_result)
    all_preds['Backpropagation'] = bp_pred

    print(bp_result)

    # =====================================================
    # Comparison
    # =====================================================

    print("\n[6] Comparison")

    comparison_df = build_comparison_table(results)

    print_comparison_table(comparison_df)

    comparison_csv = os.path.join(
        MODEL_DIR,
        'comparison_results.csv'
    )

    comparison_df.to_csv(
        comparison_csv,
        index=False
    )

    # =====================================================
    # Visualisasi Hasil
    # =====================================================

    print("\n[7] Visualisasi Hasil")

    plot_predictions_comparison(
        y_true,
        all_preds
    )

    plot_metrics_bar(
        comparison_df
    )

    # =====================================================
    # Save Results JSON
    # =====================================================

    results_path = os.path.join(
        MODEL_DIR,
        'results.json'
    )

    save_data = {
        'comparison': results
    }

    with open(results_path, 'w') as f:
        json.dump(
            save_data,
            f,
            indent=2,
            default=float
        )

    # =====================================================
    # Save Sample Prediction
    # =====================================================

    sample_path = os.path.join(
        MODEL_DIR,
        'sample_predictions.json'
    )

    n_sample = min(200, len(y_true))

    sample_data = {
        'actual':
            y_true[:n_sample].tolist(),

        'linear_regression':
            lr_pred[:n_sample].tolist(),

        'ann':
            ann_pred[:n_sample].tolist(),

        'lstm':
            lstm_pred[:n_sample].tolist()
            if len(lstm_pred) >= n_sample
            else lstm_pred.tolist(),

        'backpropagation':
            bp_pred[:n_sample].tolist()
    }

    with open(sample_path, 'w') as f:
        json.dump(
            sample_data,
            f,
            default=float
        )

    # =====================================================
    # Finish
    # =====================================================

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("TRAINING SELESAI")
    print("=" * 60)

    print(f"\nTotal Time : {elapsed:.2f} detik")

    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()