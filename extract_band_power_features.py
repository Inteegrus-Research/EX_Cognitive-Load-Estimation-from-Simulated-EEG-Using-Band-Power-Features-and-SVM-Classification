import os
import glob
import pandas as pd
import numpy as np
from scipy.signal import welch
import matplotlib.pyplot as plt

# === Metadata Generation ===
output_dir = '/mnt/data/eeg_cognitive_load_dataset'
file_paths = glob.glob(os.path.join(output_dir, '*.csv'))

data_entries = []
for fp in file_paths:
    label = 'low' if 'low' in os.path.basename(fp) else 'high'
    data_entries.append({'file': fp, 'label': label})

metadata_df = pd.DataFrame(data_entries).sample(frac=1).reset_index(drop=True)
print("Metadata sample:")
print(metadata_df.head(), "\n")

# === Feature Extraction Draft ===

# Define EEG bands
bands = {
    'delta': (1, 4),
    'theta': (4, 7),
    'alpha': (8, 12),
    'beta': (13, 30),
    'gamma': (30, 45)
}

def extract_band_powers(filepath, fs=256):
    """Extract band power features using Welch's method for one sample."""
    df = pd.read_csv(filepath, index_col=0)
    data = df.values.T  # shape: (channels, time)
    features = []
    for ch in range(data.shape[0]):
        freqs, psd = welch(data[ch], fs=fs, nperseg=512)
        for band, (low, high) in bands.items():
            # Integrate PSD over the band
            idx = np.logical_and(freqs >= low, freqs <= high)
            band_power = np.trapz(psd[idx], freqs[idx])
            features.append(band_power)
    return np.array(features)

# Build feature matrix and labels
feature_list = []
labels = []
for _, row in metadata_df.iterrows():
    feature_list.append(extract_band_powers(row['file']))
    labels.append(0 if row['label']=='low' else 1)

X_features = np.vstack(feature_list)  # shape: (200, 8 channels * 5 bands)
y = np.array(labels)

print("Feature matrix shape:", X_features.shape)
print("Labels shape:", y.shape)

# Optional: show average feature values for low vs high
feat_df = pd.DataFrame(X_features, columns=[f"{band}_ch{ch}" for ch in range(8) for band in bands])
feat_df['label'] = labels
print("\nAverage band power per label:")
print(feat_df.groupby('label').mean())
