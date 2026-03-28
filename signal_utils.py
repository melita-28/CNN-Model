import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

def compute_stft(data, feature_idx=0, nperseg=30, noverlap=25):
    """
    Compute STFT over a 1D sequence using scipy.signal.stft
    data: (N, num_features) multivariate signal array
    """
    x = data[:, feature_idx]
    
    # stft parameters
    # window = 'hann'
    f, t, Zxx = signal.stft(x, nperseg=nperseg, noverlap=noverlap, return_onesided=True)
    
    # Spectrogram magnitude squared: S(t, f) = |STFT(t, f)|^2
    spectrogram = np.abs(Zxx) ** 2
    
    return f, t, spectrogram

def extract_spectrogram_features(data, lookback=64, nperseg=16, noverlap=12):
    """
    Splits the entire time series `data` (N, F) into sliding blocks of length `lookback`.
    For each block, computes the STFT for all features to form multi-channel spectrogram inputs for CNN.
    """
    total_timesteps, num_features = data.shape
    X_samples = []
    
    for i in range(total_timesteps - lookback):
        block = data[i : i + lookback]
        channels = []
        for f_idx in range(num_features):
            _, _, S = compute_stft(block, f_idx, nperseg=nperseg, noverlap=noverlap)
            channels.append(S)
            
        # S shape: (Freqs, Times) -> channels is list of (Freqs, Times)
        # Convert to numpy array of shape (num_features, Freqs, Times)
        S_tensor = np.stack(channels, axis=0)
        X_samples.append(S_tensor)
        
    return np.array(X_samples)

def create_dataset(data, targets_close_price, lookback=64, horizon=1, nperseg=16, noverlap=12):
    """
    data: (N, num_features) scaled multivariate data
    targets_close_price: (N, 1) or (N,) scaled target values
    """
    X = extract_spectrogram_features(data, lookback, nperseg, noverlap)
    
    y = []
    for i in range(data.shape[0] - lookback):
        # We want to predict p(t_current + horizon), where t_current is the last timestep of the block
        # Block ends at i + lookback - 1. Target is at i + lookback - 1 + horizon.
        target_idx = i + lookback - 1 + horizon
        if target_idx < data.shape[0]:
            y.append(targets_close_price[target_idx])
        else: # Cannot predict past the end of the data
            X = X[:len(y)]  # Truncate X to match length
            break
            
    return X, np.array(y)
