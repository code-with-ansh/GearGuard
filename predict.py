import joblib
import pandas as pd
import numpy as np
from src.feature_engineering import extract_features

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
pca = joblib.load("models/pca.pkl")


def predict_fault(file):

    file.seek(0)

    # read tab separated vibration data
    data = pd.read_csv(file, sep="\t", header=None)

    # convert everything to numeric
    data = data.apply(pd.to_numeric, errors="coerce")

    # flatten all columns into one vibration signal
    signal = data.values.flatten()

    # remove NaN
    signal = signal[~np.isnan(signal)]

    if len(signal) == 0:
        raise ValueError("Uploaded file contains no numeric vibration data.")

    # feature extraction
    features = extract_features(signal)
    features = features.reshape(1, -1)

    # preprocessing
    features = scaler.transform(features)
    features = pca.transform(features)

    # prediction
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features).max()

    return prediction, prob