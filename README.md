# GearGuard — Predictive Maintenance

Real-time gearbox fault detection via vibration signal analysis.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Project Structure

```
gearbox_app/
├── app.py                  ← Main Streamlit application
├── requirements.txt
├── models/
│   ├── model.pkl           ← Best trained classifier (SVM, 97.4% acc)
│   ├── scaler.pkl          ← StandardScaler
│   ├── pca.pkl             ← PCA (95% variance)
│   └── model_name.pkl      ← Saved model name string
├── data/
│   ├── broken/             ← b30hz0.txt … b30hz90.txt
│   └── healthy/            ← h30hz0.txt … h30hz90.txt
└── README.md
```

## How It Works

1. Upload any `.txt` vibration file (tab-separated or single-column)
2. A 2 000-sample sliding window is applied across the full signal
3. 12 time-domain + frequency-domain features are extracted per window
4. StandardScaler + PCA reduce dimensionality, then the SVM classifies each window
5. Majority vote across all windows gives the final diagnosis + confidence

## Features Extracted

| # | Feature | Domain |
|---|---------|--------|
| 1 | Mean | Time |
| 2 | Std Dev | Time |
| 3 | RMS | Time |
| 4 | Peak | Time |
| 5 | Kurtosis | Time |
| 6 | Skewness | Time |
| 7 | Crest Factor | Time |
| 8 | Shape Factor | Time |
| 9 | FFT Mean | Frequency |
| 10 | FFT Std | Frequency |
| 11 | FFT Max | Frequency |
| 12 | Spectral Energy | Frequency |

## Model Comparison

| Model | Accuracy |
|-------|----------|
| SVM (best) | 97.39% |
| Random Forest | 96.65% |
| KNN | 96.90% |
