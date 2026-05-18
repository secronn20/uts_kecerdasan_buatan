import os
import sys
import json
import pickle
import warnings
import numpy as np

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.preprocessing import WINDOW_SIZE

app = Flask(__name__)
app.secret_key = 'solar_energy_secret'

MODEL_DIR = os.path.join(ROOT, 'models')

models = {}
scalers = {}


# =========================================================
# LOAD MODELS
# =========================================================

def load_all_models():

    global models, scalers

    print("\nLoading Models...\n")

    # =====================================================
    # Load Scaler
    # =====================================================

    try:

        with open(
            os.path.join(MODEL_DIR, 'scaler_X.pkl'),
            'rb'
        ) as f:

            scalers['X'] = pickle.load(f)

        with open(
            os.path.join(MODEL_DIR, 'scaler_y.pkl'),
            'rb'
        ) as f:

            scalers['y'] = pickle.load(f)

        print("✓ Scaler Loaded")

    except Exception as e:

        print(f"✗ Scaler Error : {e}")

    # =====================================================
    # Linear Regression
    # =====================================================

    try:

        with open(
            os.path.join(MODEL_DIR, 'linear_regression.pkl'),
            'rb'
        ) as f:

            models['linear_regression'] = pickle.load(f)

        print("✓ Linear Regression Loaded")

    except Exception as e:

        print(f"✗ Linear Regression : {e}")

    # =====================================================
    # ANN
    # =====================================================

    try:

        from tensorflow import keras

        models['ann'] = keras.models.load_model(
            os.path.join(MODEL_DIR, 'ann_model.keras'),
            compile=False
        )

        print("✓ ANN Loaded")

    except Exception as e:

        print(f"✗ ANN : {e}")

    # =====================================================
    # LSTM
    # =====================================================

    try:

        from tensorflow import keras

        models['lstm'] = keras.models.load_model(
            os.path.join(MODEL_DIR, 'lstm_model.keras'),
            compile=False
        )

        print("✓ LSTM Loaded")

    except Exception as e:

        print(f"✗ LSTM : {e}")

    # =====================================================
    # K-Means
    # =====================================================

    try:

        with open(
            os.path.join(MODEL_DIR, 'kmeans.pkl'),
            'rb'
        ) as f:

            models['kmeans'] = pickle.load(f)

        print("✓ K-Means Loaded")

    except Exception as e:

        print(f"✗ K-Means : {e}")

    # =====================================================
    # Backpropagation
    # =====================================================

    try:

        with open(
            os.path.join(MODEL_DIR, 'backprop_model.pkl'),
            'rb'
        ) as f:

            models['backprop'] = pickle.load(f)

        print("✓ Backpropagation Loaded")

    except Exception as e:

        print(f"✗ Backpropagation : {e}")


# =========================================================
# BUILD FEATURE
# =========================================================

def build_feature_vector(data):

    dc_power = float(data.get('dc_power', 0))
    hour = float(data.get('hour', 12))
    minute = float(data.get('minute', 0))
    day_of_week = float(data.get('day_of_week', 0))
    day = float(data.get('day', 1))
    month = float(data.get('month', 1))

    time_of_day = hour + (minute / 60)

    features = np.array([[
        dc_power,
        hour,
        minute,
        day_of_week,
        day,
        month,
        time_of_day,
        0.0,
        0.0,
        0.0
    ]], dtype=np.float32)

    return features


# =========================================================
# PREDICTION
# =========================================================

def predict_all(features):

    if 'X' not in scalers:

        return {
            'error': 'Model belum dilatih'
        }

    scaled = scalers['X'].transform(features)

    results = {}

    # =====================================================
    # Linear Regression
    # =====================================================

    if 'linear_regression' in models:

        pred = models['linear_regression'].predict(scaled)

        pred = scalers['y'].inverse_transform(
            pred.reshape(-1, 1)
        ).ravel()[0]

        results['Linear Regression'] = round(
            max(0, float(pred)),
            2
        )

    # =====================================================
    # ANN
    # =====================================================

    if 'ann' in models:

        pred = models['ann'].predict(
            scaled,
            verbose=0
        ).ravel()

        pred = scalers['y'].inverse_transform(
            pred.reshape(-1, 1)
        ).ravel()[0]

        results['ANN'] = round(
            max(0, float(pred)),
            2
        )

    # =====================================================
    # LSTM
    # =====================================================

    if 'lstm' in models:

        sequence = np.repeat(
            scaled,
            WINDOW_SIZE,
            axis=0
        )

        sequence = sequence.reshape(
            1,
            WINDOW_SIZE,
            scaled.shape[1]
        )

        pred = models['lstm'].predict(
            sequence,
            verbose=0
        ).ravel()

        pred = scalers['y'].inverse_transform(
            pred.reshape(-1, 1)
        ).ravel()[0]

        results['LSTM'] = round(
            max(0, float(pred)),
            2
        )

    # =====================================================
    # K-Means
    # =====================================================

    if 'kmeans' in models:

        cluster = int(
            models['kmeans'].predict(scaled)[0]
        )

        cluster_map = {
            0: 'Produksi Rendah',
            1: 'Produksi Sedang',
            2: 'Produksi Tinggi',
            3: 'Produksi Sangat Tinggi'
        }

        results['K-Means'] = cluster_map.get(
            cluster,
            f'Cluster {cluster}'
        )

    # =====================================================
    # Backpropagation
    # =====================================================

    if 'backprop' in models:

        pred = models['backprop'].predict(scaled)

        pred = scalers['y'].inverse_transform(
            pred.reshape(-1, 1)
        ).ravel()[0]

        results['Backpropagation'] = round(
            max(0, float(pred)),
            2
        )

    return results


# =========================================================
# ROUTES
# =========================================================

@app.route('/')
def index():

    comparison = []
    trained = False

    results_path = os.path.join(
        MODEL_DIR,
        'results.json'
    )

    if os.path.exists(results_path):

        with open(results_path, 'r') as f:

            data = json.load(f)

        comparison = data.get(
            'comparison',
            []
        )

        trained = True

    return render_template(
        'index.html',
        comparison=comparison,
        trained=trained
    )


# =========================================================
# PREDICT PAGE
# =========================================================

@app.route('/predict', methods=['GET', 'POST'])
def predict():

    if request.method == 'POST':

        form_data = request.form

        features = build_feature_vector(
            form_data
        )

        predictions = predict_all(
            features
        )

        input_data = {
            'DC Power':
                form_data.get('dc_power'),

            'Hour':
                form_data.get('hour'),

            'Minute':
                form_data.get('minute'),

            'Day':
                form_data.get('day'),

            'Month':
                form_data.get('month')
        }

        return render_template(
            'results.html',
            predictions=predictions,
            input_data=input_data
        )

    return render_template('predict.html')


# =========================================================
# COMPARISON PAGE
# =========================================================

@app.route('/comparison')
def comparison():

    comparison_data = []
    sample_data = {}

    results_path = os.path.join(
        MODEL_DIR,
        'results.json'
    )

    sample_path = os.path.join(
        MODEL_DIR,
        'sample_predictions.json'
    )

    if os.path.exists(results_path):

        with open(results_path, 'r') as f:

            data = json.load(f)

        comparison_data = data.get(
            'comparison',
            []
        )

    if os.path.exists(sample_path):

        with open(sample_path, 'r') as f:

            sample_data = json.load(f)

    return render_template(
        'comparison.html',
        comparison=comparison_data,
        sample=sample_data
    )


# =========================================================
# ABOUT PAGE
# =========================================================

@app.route('/about')
def about():

    return render_template('about.html')


# =========================================================
# API PREDICT
# =========================================================

@app.route('/api/predict', methods=['POST'])
def api_predict():

    data = request.get_json()

    features = build_feature_vector(data)

    predictions = predict_all(features)

    return jsonify({
        'status': 'success',
        'predictions': predictions
    })


# =========================================================
# API RESULTS
# =========================================================

@app.route('/api/results')
def api_results():

    results_path = os.path.join(
        MODEL_DIR,
        'results.json'
    )

    if os.path.exists(results_path):

        with open(results_path, 'r') as f:

            data = json.load(f)

        return jsonify(data)

    return jsonify({
        'error': 'results.json tidak ditemukan'
    })


# =========================================================
# MAIN
# =========================================================

if __name__ == '__main__':

    print("\n" + "=" * 50)
    print("SOLAR ENERGY DASHBOARD")
    print("=" * 50)

    load_all_models()

    print("\nServer Running:")
    print("http://127.0.0.1:5000")

    print("=" * 50 + "\n")

    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000
    )