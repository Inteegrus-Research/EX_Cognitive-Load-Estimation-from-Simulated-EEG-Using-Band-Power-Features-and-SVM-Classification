# 🧠 Cognitive Load Estimation from Simulated EEG Using Band-Power Features and SVM Classification
_A Feature-Based SVM Classification Pipeline_

This repository contains a modular pipeline for estimating cognitive load using synthetic EEG signals. It includes signal simulation, frequency-domain feature extraction, and classification using a support vector machine (SVM). Designed for rapid prototyping, interpretability, and reproducibility, this project contrasts lightweight feature-based models with deep learning approaches.

---

## 🛠️ Tech Stack

- Python 3.x  
- NumPy & SciPy for signal generation and PSD computation  
- Pandas for data handling  
- Scikit-learn for SVM modeling and evaluation  
- Matplotlib for visualization  
- Docker (optional) for reproducible environments  

---

## 🚀 Features

- 🎛️ Synthetic EEG signal generation with noise and blink-like artifacts  
- 📊 Band-power feature extraction using Welch’s method  
- 🧠 SVM classifier for low vs. high cognitive load detection  
- 📈 Evaluation metrics: accuracy, F1-score, ROC AUC, confusion matrix  
- 🔍 Ablation studies and statistical validation  
- 🐳 Docker-ready setup for reproducibility  

---

<pre>
## 📂 Folder Structure

CognitiveLoad_EEG_Classifier/ 
  ├── data/ # Synthetic EEG CSV files (low/high cognitive load) 
  ├── models/ # Saved models (optional) 
  ├── logs/ # Evaluation logs and metrics (optional) │ 
  ├── generate_cognitive_load_dataset.py # Phase 1: EEG signal simulation and saving 
  ├── extract_band_power_features.py # Phase 2: Feature extraction using Welch's method 
  ├── train_svm_classifier.py # Phase 3: SVM training, evaluation, and plotting 
  ├── README.md # Project overview and structure 
  ├── Paper.docx # Academic write-up 
  ├── screenshot.pdf # Visual reference of folder layout
</pre>


---

## 🧪 How It Works

1. **Generate Dataset** → Simulate EEG signals for low/high cognitive load using `generate_cognitive_load_dataset.py`  
2. **Extract Features** → Compute band-power features with `extract_band_power_features.py`  
3. **Train Classifier** → Train and evaluate SVM using `train_svm_classifier.py`  

---

## 📌 Applications

- Cognitive workload monitoring  
- Neuroergonomic system design  
- EEG-based educational research  
- Feature-based BCI prototyping  

---

## 📄 Documentation

- `Paper.docx`: Formal manuscript detailing methodology, results, and discussion  
- `screenshot.pdf`: Visual reference of folder layout and pipeline structure  

---

## 🔓 License

This project is licensed under the MIT License. Free to use, modify, and extend.

---

## 👤 Author

**Keerthi Kumar K J**  
📧 inteegrus.research@gmail.com
