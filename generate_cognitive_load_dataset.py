import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration for Phase 1: Cognitive Load Estimator
num_channels = 8
sampling_rate = 256
duration = 20  # seconds
num_samples_per_class = 100
output_dir = '/mnt/data/eeg_cognitive_load_dataset'

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Time vector
t = np.arange(0, duration, 1/sampling_rate)

def generate_band_signal(f_low, f_high):
    """Generate a brainwave signal in a given frequency band."""
    freq = np.random.uniform(f_low, f_high)
    return np.sin(2 * np.pi * freq * t)

def add_noise_and_artifacts(signal, noise_level=0.5, num_spikes=5):
    """Add white noise and blink-like spike artifacts to a signal."""
    noisy = signal + np.random.normal(0, noise_level, signal.shape)
    for _ in range(num_spikes):
        center = np.random.randint(0, len(t))
        width = np.random.randint(5, 20)
        spike = np.exp(-0.5 * ((np.arange(len(t)) - center) / width)**2)
        noisy += spike * np.random.uniform(1, 2)
    return noisy

def save_sample(data, label, idx):
    """Save a single sample as CSV."""
    df = pd.DataFrame(data.T, index=t, columns=[f'ch{i}' for i in range(num_channels)])
    filename = f"{label}_{idx:03d}.csv"
    df.to_csv(os.path.join(output_dir, filename))

# Generate Cognitive Load signals
for label, (f_low, f_high) in [('low', (4, 7)), ('high', (14, 40))]:
    for i in range(num_samples_per_class):
        signals = np.array([
            add_noise_and_artifacts(generate_band_signal(f_low, f_high))
            for _ in range(num_channels)
        ])
        save_sample(signals, label, i+1)

print(f"Cognitive load dataset saved to: {output_dir}")

# Plot example waveforms for low vs high load (channel 0)
low_sample = pd.read_csv(os.path.join(output_dir, 'low_001.csv'), index_col=0)
high_sample = pd.read_csv(os.path.join(output_dir, 'high_001.csv'), index_col=0)

plt.figure(figsize=(10, 4))
plt.plot(low_sample.index, low_sample['ch0'])
plt.title('Low Cognitive Load Sample (Channel 0)')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(high_sample.index, high_sample['ch0'])
plt.title('High Cognitive Load Sample (Channel 0)')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.tight_layout()
plt.show()
