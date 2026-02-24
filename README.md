<div align="center">

```
░█████╗░██╗██████╗░  ░██████╗███████╗███╗░░██╗░██████╗███████╗
██╔══██╗██║██╔══██╗  ██╔════╝██╔════╝████╗░██║██╔════╝██╔════╝
███████║██║██████╔╝  ╚█████╗░█████╗░░██╔██╗██║╚█████╗░█████╗░░
██╔══██║██║██╔══██╗  ░╚═══██╗██╔══╝░░██║╚████║░╚═══██╗██╔══╝░░
██║░░██║██║██║░░██║  ██████╔╝███████╗██║░╚███║██████╔╝███████╗
╚═╝░░╚═╝╚═╝╚═╝░░╚═╝  ╚═════╝░╚══════╝╚═╝░░╚══╝╚═════╝░╚══════╝
```

# 🌬️ Air Quality Classifier

> *Predicting air quality categories from EPA sensor data — with intelligent feature engineering, SMOTE balancing, and a fully automated ML pipeline.*

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-00C853?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blueviolet?style=for-the-badge)

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Data Source](#-data-source)
- [Dataset Features](#-dataset-features)
- [Project Pipeline](#-project-pipeline)
- [Feature Engineering](#-feature-engineering)
- [Feature Selection](#-feature-selection)
- [Class Imbalance — SMOTE](#-class-imbalance--smote)
- [Modeling](#-modeling)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Results](#-results)

---

## 🌍 Overview

The **Air Quality Classifier** is an end-to-end machine learning system that predicts air quality categories — from `Good` to `Hazardous` — using historical EPA sensor readings. The system handles the full ML lifecycle: data scraping, preprocessing, feature engineering, class balancing, hyperparameter tuning, and model persistence.

**Target Variable:** `Category`

| Label | AQI Range |
|---|---|
| 🟢 Good | 0 – 50 |
| 🟡 Moderate | 51 – 100 |
| 🟠 Unhealthy for Sensitive Groups | 101 – 150 |
| 🔴 Unhealthy | 151 – 200 |
| 🟣 Very Unhealthy | 201 – 300 |
| ⚫ Hazardous | 301+ |

---

## 🌐 Data Source

Data is scraped directly from the **U.S. Environmental Protection Agency (EPA) Air Quality System**:

```
https://aqs.epa.gov/aqsweb/airdata
```

The scraper downloads historical daily AQI summary files, parses them, and consolidates them into a single structured dataset ready for modeling.

---

## 📊 Dataset Features

| Feature | Type | Description |
|---|---|---|
| `AQI` | Numerical | Air Quality Index value |
| `Defining Parameter` | Categorical | Pollutant driving the AQI (e.g. Ozone, PM2.5) |
| `Defining Site` | Categorical | Monitoring station identifier |
| `Number of Sites Reporting` | Numerical | Count of active reporting stations |
| `Month` | Numerical | Month of observation (1–12) |
| `Day` | Numerical | Day of observation |

---

## ⚙️ Project Pipeline

```
Raw Data (EPA)
     │
     ▼
 Web Scraper
     │
     ▼
  Preprocessing
  ├── SimpleImputer (mean / most_frequent)
  ├── StandardScaler (numerical)
  └── OrdinalEncoder (categorical)
     │
     ▼
 Feature Engineering
  ├── Season
  ├── Month_x_Sites
  └── AQI_x_Sites
     │
     ▼
 Skewness Handling
  └── np.log1p() for features with skewness > 60%
     │
     ▼
 Feature Selection
  └── Random Forest Classifier (importance threshold)
     │
     ▼
 SMOTE Oversampling
     │
     ▼
 Model Training
  ├── OneVsRest — LogisticRegression (L1/L2)
  └── OneVsOne  — LogisticRegression (L1/L2)
     │
     ▼
 GridSearchCV Hyperparameter Tuning
     │
     ▼
 Saved Model (.joblib)
```

---

## 🛠️ Feature Engineering

Three new features were derived to improve model generalization:

```python
# Season — captures annual pollution cycles (ozone peaks in summer, PM2.5 in winter)
df['Season'] = df['Month'].map({
    12: 'Winter', 1: 'Winter', 2: 'Winter',
    3: 'Spring', 4: 'Spring', 5: 'Spring',
    6: 'Summer', 7: 'Summer', 8: 'Summer',
    9: 'Fall',   10: 'Fall',  11: 'Fall'
})

# Interaction: Month × Number of Sites (captures seasonal reporting patterns)
df['Month_x_Sites'] = df['Month'] * df['Number of Sites Reporting']

# Interaction: AQI × Number of Sites (scales AQI by sensor coverage)
df['AQI_x_Sites'] = df['AQI'] * df['Number of Sites Reporting']
```

**Skewness Handling** — features with skewness above **60%** are log-transformed to normalize their distribution:

```python
for col in num_cols:
    if df[col].skew() > 0.6:
        df[col] = np.log1p(df[col])
```

---

## 🎯 Feature Selection

Feature selection was performed using a **Random Forest Classifier** to rank features by importance and eliminate low-signal variables before model training:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

rf_selector = RandomForestClassifier(n_estimators=100, random_state=42)
rf_selector.fit(X_train, y_train)

selector = SelectFromModel(rf_selector, prefit=True)
X_train_selected = selector.transform(X_train)
```

This removes noisy features and reduces overfitting risk, resulting in a leaner, more generalizable model.

---

## ⚖️ Class Imbalance — SMOTE

AQI data is naturally imbalanced — `Good` and `Moderate` days dominate while `Hazardous` days are rare. **SMOTE** (Synthetic Minority Oversampling Technique) was applied to balance the training set:

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
```

> ⚠️ SMOTE is applied **only on training data** — never on validation or test sets.

---

## 🤖 Modeling

Two multi-class strategies were evaluated using **Logistic Regression** with L1/L2 regularization:

| Strategy | Description |
|---|---|
| **OneVsRest (OVR)** | Trains one classifier per class against all others |
| **OneVsOne (OVO)** | Trains one classifier per pair of classes |

Hyperparameters were tuned via **GridSearchCV**:

```python
param_grid = {
    'model__estimator__C':       [0.01, 0.1, 1, 10, 100],
    'model__estimator__penalty': ['l1', 'l2']
}
```

Models are saved and loaded using **joblib**:

```python
import joblib

# Save
joblib.dump(grid.best_estimator_, 'models/ovo_best_model.joblib')

# Load for inference
model = joblib.load('models/ovo_best_model.joblib')
predictions = model.predict(X_new)
```

---

## 📁 Project Structure

```
air-quality-classifier/
│
├── data/
│   └── aqi.csv                  # Scraped & consolidated dataset
│
├── models/
│   ├── ovr_best_model.joblib    # Best OVR model
│   ├── ovo_best_model.joblib    # Best OVO model
│   ├── grid_ovr.joblib          # Full OVR GridSearch object
│   └── grid_ovo.joblib          # Full OVO GridSearch object
│
├── src/
│   ├── scraper.py               # EPA data scraper
│   ├── tuning.py                # StartTuning class — full ML pipeline
│   └── features.py              # Feature engineering utilities
│
├── notebooks/
│   └── exploration.ipynb        # EDA & prototyping
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/air-quality-classifier.git
cd air-quality-classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Scrape the data**
```bash
python src/scraper.py
```

**4. Run the full training pipeline**
```bash
python src/tuning.py
```

**5. Load a saved model for inference**
```python
from src.tuning import StartTuning

model = StartTuning.load_model('models/ovo_best_model.joblib')
predictions = model.predict(X_new)
```

---

## 📦 Requirements

```
scikit-learn>=1.3
imbalanced-learn>=0.11
pandas>=2.0
numpy>=1.24
joblib>=1.3
requests>=2.31
beautifulsoup4>=4.12
```

---

## 📈 Results

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| OVR — Logistic Regression | — | — |
| OVO — Logistic Regression | — | — |

> Fill in your results after running `tuning.py`.

---

<div align="center">

**Built with 🌿 for cleaner air and cleaner code.**

*Data sourced from the [U.S. EPA Air Quality System](https://aqs.epa.gov/aqsweb/airdata)*

</div>
