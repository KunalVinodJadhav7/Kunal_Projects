import numpy as np
import pandas as pd
from scipy.fft import fft

def extract_har_features(window):
    features = {}

    for axis in ["accX", "accY", "accZ"]:
        signal = window[axis]

        # Time domain
        features[f"tBodyAcc-mean()-{axis[-1]}"] = np.mean(signal)
        features[f"tBodyAcc-std()-{axis[-1]}"] = np.std(signal)
        features[f"tBodyAcc-max()-{axis[-1]}"] = np.max(signal)
        features[f"tBodyAcc-min()-{axis[-1]}"] = np.min(signal)
        features[f"tBodyAcc-energy()-{axis[-1]}"] = np.sum(signal**2)

        # Frequency domain
        fft_vals = np.abs(fft(signal))
        features[f"fBodyAcc-mean()-{axis[-1]}"] = np.mean(fft_vals)
        features[f"fBodyAcc-energy()-{axis[-1]}"] = np.sum(fft_vals**2)

    return pd.DataFrame([features])