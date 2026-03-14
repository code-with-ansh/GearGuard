import numpy as np
from scipy.stats import kurtosis, skew
from scipy.fft import fft

def extract_features(signal):

    s = signal.flatten()

    # Time-domain features
    mean = np.mean(s)
    std = np.std(s)
    rms = np.sqrt(np.mean(s**2))
    peak = np.max(np.abs(s))
    kurt = kurtosis(s)
    sk = skew(s)

    crest = peak / rms if rms != 0 else 0
    shape = rms / np.mean(np.abs(s)) if np.mean(np.abs(s)) != 0 else 0

    # Frequency-domain
    fft_vals = np.abs(fft(s))

    freq_mean = np.mean(fft_vals)
    freq_std = np.std(fft_vals)
    freq_max = np.max(fft_vals)

    spectral_energy = np.sum(fft_vals**2)

    return np.array([
        mean,std,rms,peak,kurt,sk,
        crest,shape,
        freq_mean,freq_std,freq_max,
        spectral_energy
    ])