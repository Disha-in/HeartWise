# ❤️ HeartWise — Heart Disease Risk Prediction

An AI-powered heart disease risk screening application built using a deep learning regression model trained on clinical patient data.

---

## Overview

HeartWise predicts a patient's heart disease risk percentage (0–100%) based on 13 clinical health parameters. Unlike traditional binary classifiers that only say "disease or no disease", HeartWise provides a continuous risk score — giving more nuanced and clinically useful information.

The application includes a full web interface with global statistics, an interactive risk calculator, disease information, and a prevention guide.

---

## Features

- **AI Risk Prediction** — Neural network model predicts exact heart disease risk percentage
- **Live Dashboard** — Real-time CVD statistics based on WHO 2023 estimates
- **Global Statistics** — World map and India state-wise CVD burden charts
- **Interactive Risk Calculator** — All 13 parameters with explanations and normal ranges
- **Heart Disease Guide** — Information on 6 major cardiovascular conditions
- **Prevention Guide** — Evidence-based lifestyle recommendations

---

## Project Structure

```
HeartWiseProject/
│
├── data/
│   └── heart_disease_risk.csv      # 10,000 patient dataset
│
├── notebooks/
│   └── HeartWise_EDA.ipynb         # Exploratory data analysis
│
├── src/
│   ├── preprocess.py               # Data loading, splitting, standardization
│   ├── model.py                    # Neural network training
│   └── evaluate.py                 # Model evaluation and subgroup analysis
│
├── app.py                          # Streamlit web application
├── best_model.keras                # Saved trained model
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Model Details

| Property | Value |
|----------|-------|
| Type | Regression (ANN) |
| Architecture | 13 → 64 → 32 → 16 → 1 |
| Activation | ReLU (hidden), Sigmoid (output) |
| Regularization | BatchNormalization + Dropout (0.2) |
| Optimizer | Adam (lr=0.001) |
| Loss Function | Mean Squared Error |

**Test Set Performance:**

| Metric | Value |
|--------|-------|
| MAE | 0.41% |
| RMSE | 0.55% |
| R² | 0.9986 |
| Predictions within 1% | 95.1% |
| Predictions within 2% | 99.6% |

> **Note:** These results are on a synthetic dataset. Real-world clinical performance may differ. Validation on actual patient data is recommended before any clinical use.

---

## Input Features

| Feature | Description |
|---------|-------------|
| AGE | Patient age (30–79) |
| GENDER | 0 = Female, 1 = Male |
| CHEST_PAIN | Type 0–4 (0 = none, 4 = classic angina) |
| RESTING_BP | Resting blood pressure (mmHg) |
| SERUM_CHOLESTROL | Total cholesterol (mg/dL) |
| TRI_GLYCERIDE | Triglycerides (mg/dL) — strongest predictor |
| LDL | Bad cholesterol (mg/dL) |
| HDL | Good cholesterol (mg/dL) — protective factor |
| FBS | Fasting blood sugar (0 = normal, 1 = high) |
| RESTING_ECG | ECG result (0 = normal, 1–2 = abnormal) |
| MAX_HEART_RATE | Max heart rate achieved (bpm) |
| ECHO | Echocardiogram (0 = normal, 1 = abnormal) |
| TMT | Treadmill test (0 = negative, 1 = positive) |

---

## Installation & Setup

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/HeartWiseProject.git
cd HeartWiseProject
```

**2. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Train the model** (skip if best_model.keras is already present)
```bash
python src/model.py
```

**5. Run the application**
```bash
streamlit run app.py
```

---

## Disclaimer

HeartWise is for educational and screening purposes only. It does not replace professional medical advice. Always consult a qualified cardiologist for diagnosis and treatment.
