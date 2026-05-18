import os
import pickle
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


def train(X, n_clusters=4, save_dir=None):

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    silhouette = silhouette_score(X, labels)

    if save_dir:

        os.makedirs(save_dir, exist_ok=True)

        model_path = os.path.join(
            save_dir,
            'kmeans.pkl'
        )

        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

    return model, labels, silhouette


def predict(model, X):

    return model.predict(X)


def load_model(model_path):

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    return model


def get_pca_projection(X):

    pca = PCA(
        n_components=2,
        random_state=42
    )

    X_2d = pca.fit_transform(X)

    return X_2d, pca