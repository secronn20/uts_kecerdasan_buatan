"""
backpropagation.py
==================
Implementasi Backpropagation MANUAL menggunakan NumPy murni.
Arsitektur: Input(10) → Hidden1(64, ReLU) → Hidden2(32, ReLU) → Output(1, Linear)
Optimizer: Mini-Batch Gradient Descent dengan momentum.
"""

import os
import pickle
import numpy as np


class BackpropNetwork:
    """
    Jaringan saraf tiruan 3-layer dengan backpropagation manual.
    Tidak menggunakan library ML manapun — hanya NumPy.
    """

    def __init__(self, layer_sizes: list, learning_rate: float = 0.01,
                 momentum: float = 0.9, seed: int = 42):
        """
        layer_sizes : [input_dim, hidden1, hidden2, output_dim]
        """
        np.random.seed(seed)
        self.lr = learning_rate
        self.momentum = momentum
        self.layer_sizes = layer_sizes
        self.history = {'loss': [], 'val_loss': []}

        # Inisialisasi bobot (He initialization) dan bias
        self.weights = []
        self.biases  = []
        self.v_w = []   # momentum untuk weights
        self.v_b = []   # momentum untuk biases

        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            std = np.sqrt(2.0 / fan_in)  # He init
            W = np.random.randn(fan_in, layer_sizes[i + 1]) * std
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(W)
            self.biases.append(b)
            self.v_w.append(np.zeros_like(W))
            self.v_b.append(np.zeros_like(b))

    # ──────────────────── Aktivasi ────────────────────

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_grad(z):
        return (z > 0).astype(float)

    # ──────────────────── Forward Pass ─────────────────

    def _forward(self, X):
        """Hitung aktivasi setiap layer, kembalikan daftar (z, a)."""
        cache = []
        a = X
        n_layers = len(self.weights)

        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            if i < n_layers - 1:          # hidden layers → ReLU
                a_new = self._relu(z)
            else:                         # output layer → linear
                a_new = z
            cache.append((z, a, a_new))
            a = a_new

        return a, cache  # a = output

    # ──────────────────── Backward Pass ────────────────

    def _backward(self, y_true, output, cache):
        """
        Hitung gradien menggunakan aturan rantai (chain rule)
        dan perbarui bobot dengan momentum.
        """
        m = y_true.shape[0]
        n_layers = len(self.weights)

        # Loss: MSE  → dL/d_output = 2/m * (output - y)
        delta = (2 / m) * (output - y_true)

        for i in reversed(range(n_layers)):
            z, a_prev, a_curr = cache[i]

            if i < n_layers - 1:          # hidden layer → perlu ReLU grad
                delta = delta * self._relu_grad(z)

            dW = a_prev.T @ delta
            db = np.sum(delta, axis=0, keepdims=True)

            # Backprop delta ke layer sebelumnya
            if i > 0:
                delta = delta @ self.weights[i].T

            # Update dengan momentum
            self.v_w[i] = self.momentum * self.v_w[i] - self.lr * dW
            self.v_b[i] = self.momentum * self.v_b[i] - self.lr * db
            self.weights[i] += self.v_w[i]
            self.biases[i]  += self.v_b[i]

    # ──────────────────── Training Loop ────────────────

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            epochs: int = 100, batch_size: int = 64):
        y_train = y_train.reshape(-1, 1)
        if y_val is not None:
            y_val = y_val.reshape(-1, 1)

        n = X_train.shape[0]

        for epoch in range(1, epochs + 1):
            # Shuffle mini-batch
            idx = np.random.permutation(n)
            X_sh, y_sh = X_train[idx], y_train[idx]

            for start in range(0, n, batch_size):
                Xb = X_sh[start: start + batch_size]
                yb = y_sh[start: start + batch_size]
                output, cache = self._forward(Xb)
                self._backward(yb, output, cache)

            # Kalkulasi loss
            train_pred, _ = self._forward(X_train)
            train_loss = np.mean((train_pred - y_train) ** 2)
            self.history['loss'].append(float(train_loss))

            if X_val is not None:
                val_pred, _ = self._forward(X_val)
                val_loss = np.mean((val_pred - y_val) ** 2)
                self.history['val_loss'].append(float(val_loss))

            if epoch % 20 == 0 or epoch == 1:
                val_str = f" | val_loss: {val_loss:.6f}" if X_val is not None else ''
                print(f"[Backprop] Epoch {epoch:>3}/{epochs} | loss: {train_loss:.6f}{val_str}")

        return self

    # ──────────────────── Prediksi & Simpan ────────────

    def predict(self, X):
        output, _ = self._forward(X)
        return output.ravel()

    def save(self, save_dir: str = 'models'):
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'backprop_model.pkl')
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"[Backprop] Model disimpan → {path}")

    @staticmethod
    def load(save_dir: str = 'models') -> 'BackpropNetwork':
        path = os.path.join(save_dir, 'backprop_model.pkl')
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model


# ──────────────────── Helper functions ─────────────────

def train(X_train, y_train, X_val, y_val,
          layer_sizes=None, epochs=100, batch_size=64,
          save_dir='models') -> BackpropNetwork:
    if layer_sizes is None:
        n_feat = X_train.shape[1]
        layer_sizes = [n_feat, 64, 32, 1]

    net = BackpropNetwork(layer_sizes, learning_rate=0.005, momentum=0.9)
    net.fit(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    net.save(save_dir)
    return net


def predict(model: BackpropNetwork, X):
    return model.predict(X)


def load(save_dir: str = 'models') -> BackpropNetwork:
    return BackpropNetwork.load(save_dir)
