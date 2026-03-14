import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def preprocess_features(X):

    os.makedirs("models", exist_ok=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=0.95)
    X_pca = pca.fit_transform(X_scaled)

    joblib.dump(scaler,"models/scaler.pkl")
    joblib.dump(pca,"models/pca.pkl")

    return X_pca