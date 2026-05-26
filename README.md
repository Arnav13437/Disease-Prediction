# 🏥 Aetheris MD — AI Disease Prediction from Symptoms

**Created by Arnav Roy**

A full-stack AI-powered clinical prognosis web application that predicts diseases from symptoms using advanced machine learning classifiers. Features a premium glassmorphic dark-mode dashboard interface.

---

## ✨ Features

- **4 ML Classifiers**: Naive Bayes, Decision Tree, Random Forest, Gradient Boosting
- **Beautiful Web Dashboard**: Premium glassmorphic UI with real-time symptom search, interactive selection, and animated prognosis display
- **132 Symptom Markers**: Comprehensive symptom coverage for 41 disease categories
- **Clinical Guidance**: Detailed disease descriptions, severity assessment, and precautionary measures
- **Responsive Design**: Works seamlessly across desktop, tablet, and mobile

## 🖥️ Screenshots

Launch the app and navigate to `http://127.0.0.1:5000` to see the full interface.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train ML Models

```bash
python main.py
```

Or train all 4 models at once:

```bash
python train_all.py
```

### 3. Launch the Web App

```bash
python app.py
```

Then open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

## 📁 Project Structure

```
├── app.py                  # Flask web server (backend + API)
├── main.py                 # Model training pipeline
├── train_all.py            # Train all 4 models at once
├── infer.py                # Standalone CLI inference
├── config.yaml             # Training configuration
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Aetheris MD frontend dashboard
├── dataset/
│   ├── training_data.csv   # Kaggle training dataset (4920 samples)
│   └── test_data.csv       # Test dataset (42 samples)
├── saved_model/
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── mnb.joblib
│   └── gradient_boost.joblib
└── notebook/
    └── Disease-Prediction-from-Symptoms-checkpoint.ipynb
```

## 🧠 Algorithms

| Model | Test Accuracy |
|---|---|
| Decision Tree | 100% |
| Random Forest | 100% |
| Naive Bayes | 100% |
| Gradient Boosting | 97.6% |

## 📊 Dataset

The dataset is sourced from [Kaggle](https://www.kaggle.com/kaushil268/disease-prediction-using-machine-learning) and contains:
- **133 columns**: 132 binary symptom features + 1 prognosis label
- **4920 training samples** across 41 disease categories
- **42 test samples** for evaluation

## 🛠️ Tech Stack

- **Backend**: Python, Flask, Scikit-Learn, Pandas, NumPy
- **Frontend**: HTML5, CSS3 (Glassmorphism), Vanilla JavaScript
- **ML Models**: Saved as `.joblib` files using `joblib`
- **Fonts**: Outfit, Inter, JetBrains Mono (Google Fonts)

## 📝 Usage

### Web Application
1. Open the dashboard at `http://127.0.0.1:5000`
2. Search and select symptoms from the grid
3. Choose a prognosis engine (Random Forest recommended)
4. Click **"Run AI Prognosis"** to see the predicted disease

### CLI Inference
```bash
python infer.py
```

## ⚠️ Disclaimer

This project is for educational and demonstration purposes only. For any medical symptoms or health concerns, please consult a qualified healthcare professional.

---

**Project by Arnav Roy** · Built with ❤️ using Python & Flask
