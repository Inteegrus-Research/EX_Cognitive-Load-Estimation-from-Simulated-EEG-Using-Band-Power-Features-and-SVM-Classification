import os
import numpy as np
import pandas as pd
import glob
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# === Phase 1 Recreation: Dataset Generation ===
output_dir = '/mnt/data/eeg_cognitive_load_dataset'
os.makedirs(output_dir, exist_ok=True)

# Parameters
num_channels = 8
fs = 256
duration = 20  # seconds
num_samples = 100

t = np.arange(0, duration, 1/fs)

def gen_signal(f_low, f_high):
    freq = np.random.uniform(f_low, f_high)
    return np.sin(2 * np.pi * freq * t)

def add_noise(signal):
    noisy = signal + np.random.normal(0, 0.5, signal.shape)
    for _ in range(5):
        center = np.random.randint(0, len(t))
        width = np.random.randint(5, 20)
        spike = np.exp(-0.5 * ((np.arange(len(t)) - center) / width)**2)
        noisy += spike * np.random.uniform(1, 2)
    return noisy

# Generate and save
for label, band in [('low', (4,7)), ('high', (14,40))]:
    for i in range(1, num_samples+1):
        signals = np.array([add_noise(gen_signal(*band)) for _ in range(num_channels)])
        df = pd.DataFrame(signals.T, index=t, columns=[f'ch{c}' for c in range(num_channels)])
        df.to_csv(os.path.join(output_dir, f"{label}_{i:03d}.csv"))

# === Phase 2: Metadata and Feature Extraction ===
bands = {'delta': (1,4), 'theta': (4,7), 'alpha': (8,12), 'beta': (13,30), 'gamma': (30,45)}
file_paths = glob.glob(os.path.join(output_dir, '*.csv'))
metadata = [{'file': f, 'label': 'low' if 'low' in f else 'high'} for f in file_paths]
metadata_df = pd.DataFrame(metadata).sample(frac=1, random_state=42).reset_index(drop=True)

def extract_features(fp):
    df = pd.read_csv(fp, index_col=0)
    data = df.values.T
    feats = []
    for ch in range(data.shape[0]):
        freqs, psd = welch(data[ch], fs=fs, nperseg=512)
        for low, high in bands.values():
            idx = (freqs >= low) & (freqs <= high)
            feats.append(np.trapz(psd[idx], freqs[idx]))
    return np.array(feats)

X = np.vstack([extract_features(r['file']) for _, r in metadata_df.iterrows()])
y = np.array([0 if r['label']=='low' else 1 for _, r in metadata_df.iterrows()])

# === Phase 3: Classification with SVM ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

svm = SVC(kernel='rbf', probability=True, random_state=42).fit(X_train_s, y_train)
y_pred = svm.predict(X_test_s)
y_prob = svm.predict_proba(X_test_s)[:,1]

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, y_prob)

# === Display Results ===
print(f"Accuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")
print("Confusion Matrix:")
print(cm)

# Plot confusion matrix
plt.figure()
plt.imshow(cm, interpolation='nearest', cmap=None)
plt.colorbar()
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0,1], ['Low','High'])
plt.yticks([0,1], ['Low','High'])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')
plt.tight_layout()
plt.show()

# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr)
plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.tight_layout()
plt.show()
