# Autism & Related Disorders Prediction System
### Final Year Project — Machine Learning

---

## Project Overview

A complete machine learning system for early screening and detection of Autism Spectrum Disorder (ASD) and related neurodevelopmental conditions. The system trains **9 ML models**, evaluates them using standard metrics, and deploys the best model as a Flask web application.

---

## Project Structure

```
autism_ml_project/
│
├── train_model.py          ← Main ML training pipeline (run this first)
├── app.py                  ← Flask web application
├── requirements.txt        ← Python dependencies
│
├── data/
│   └── autism_screening.csv   ← Dataset (download or auto-generated)
│
├── models/
│   ├── best_model.pkl         ← Saved best ML model (auto-generated)
│   ├── scaler.pkl             ← Feature scaler (auto-generated)
│   └── feature_names.json     ← Feature list (auto-generated)
│
├── plots/
│   ├── 00_eda.png             ← Exploratory Data Analysis
│   ├── 01_model_comparison.png
│   ├── 02_confusion_matrices.png
│   ├── 03_roc_curves.png
│   ├── 04_feature_importance.png
│   └── 05_cross_validation.png
│
├── results/
│   └── model_comparison.csv   ← Full metrics table
│
└── templates/
    └── index.html             ← Web app UI
```

---

## Dataset

**Source:** UCI Machine Learning Repository / Kaggle  
**Link:** https://www.kaggle.com/datasets/faizunnabi/autism-screening  
**Citation:** Thabtah, F. (2017). Autism Spectrum Disorder Screening Data for Adults.

### Features Used

| Feature | Description | Type |
|---------|-------------|------|
| A1–A10 Score | AQ-10 behavioral screening answers | Integer (0/1) |
| age | Age of individual | Numeric |
| gender | Male/Female | Categorical |
| ethnicity | Ethnic background | Categorical |
| jundice | Born with jaundice | Binary |
| austim | Family member with autism | Binary |
| contry_of_res | Country of residence | Categorical |
| used_app_before | Previously used screening app | Binary |
| result | Sum of AQ-10 scores | Numeric |
| relation | Who completed the questionnaire | Categorical |

**Target:** `Class/ASD` → YES (1) / NO (0)

---

## Machine Learning Models

| # | Model | Hyperparameters |
|---|-------|----------------|
| 1 | Logistic Regression | max_iter=1000 |
| 2 | Decision Tree | max_depth=6 |
| 3 | Random Forest | n_estimators=200, max_depth=8 |
| 4 | SVM (RBF Kernel) | kernel='rbf', probability=True |
| 5 | K-Nearest Neighbors | k=7 |
| 6 | Gradient Boosting | n_estimators=200, lr=0.1 |
| 7 | Neural Network (MLP) | layers=(128,64,32), early_stopping |
| 8 | Naive Bayes | GaussianNB |
| 9 | AdaBoost | n_estimators=100 |

---

## Data Preprocessing Pipeline

Implemented in `preprocessing.py` and applied before every condition-specific model:

| Step | Method | Output |
|------|--------|--------|
| 1. Missing values | `?` → NaN, drop incomplete rows | `results/<condition>/preprocessing_report.json` |
| 2. Categorical encoding | `LabelEncoder` on text columns | `models/<condition>/category_encode.json` |
| 3. Feature selection | `SelectKBest(mutual_info_classif)` | Top-k features per dataset |
| 4. Normalization | `StandardScaler` (fit on train split) | `models/<condition>/scaler.pkl` |

---

## Evaluation Metrics (Graduation Requirements)

For each condition (Autism, ADHD, Anxiety, ID) the best model is evaluated with:

- **Accuracy**
- **Precision / Recall / F1-score**
- **Confusion Matrix** (plot + CSV)
- **ROC-AUC** (ROC curve plot)
- **10-fold cross-validation** (in `model_comparison.csv`)

**Cross-condition comparison:** Autism vs ADHD vs Anxiety vs ID

| File | Description |
|------|-------------|
| `results/<condition>/evaluation_metrics.json` | Best-model metrics + confusion matrix |
| `results/<condition>/confusion_matrix.csv` | TN, FP, FN, TP table |
| `plots/<condition>/confusion_matrix.png` | Confusion matrix heatmap |
| `plots/<condition>/roc_curve.png` | ROC curve |
| `results/condition_comparison.csv` | Side-by-side metrics for all conditions |
| `plots/condition_comparison.png` | Bar chart comparison |

View in browser after training: **http://127.0.0.1:5001/metrics**

---

## How to Run

### Step 1 — Install Dependencies
```bash
source path/to/venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Train all models + generate comparison
```bash
python3 train_all.py
```
Trains Autism, ADHD, Anxiety, and ID models, then builds `results/condition_comparison.csv`.

Individual scripts: `train_model.py`, `train_adhd.py`, `train_anxiety.py`, `train_id.py`  
Comparison only: `python3 compare_conditions.py`

### Step 3 — Run Web Application
```bash
python3 app.py
```
- Screening UI: **http://127.0.0.1:5001**
- Evaluation metrics: **http://127.0.0.1:5001/metrics**

### Web — features

- Combined screening for ASD, ADHD, Anxiety, and Intellectual Disability
- **`/predict/all`** — run all four models together
- **`/metrics`** — evaluation tables, confusion matrices, ROC plots, preprocessing summary
- **Export PDF report** from screening results

---

## Plots Generated

| Plot | Description |
|------|-------------|
| `00_eda.png` | EDA: class distribution, age, gender, AQ scores |
| `01_model_comparison.png` | All models × all metrics bar chart |
| `02_confusion_matrices.png` | Confusion matrices for top 4 models |
| `03_roc_curves.png` | ROC curves for all models |
| `04_feature_importance.png` | Feature importance of best model |
| `05_cross_validation.png` | 10-Fold CV mean ± std deviation |

---

## References

1. Thabtah, F. (2017). *ASDTests: A mobile app for ASD screening*.
2. Baron-Cohen, S. et al. (2001). *The Autism-Spectrum Quotient (AQ)*.
3. American Psychiatric Association (2013). *DSM-5 Diagnostic Criteria for ASD*.
4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825-2830.

---

## Academic Integrity Note

This system uses **real machine learning** (scikit-learn) trained on behavioral screening data. The AQ-10 questionnaire is a validated clinical instrument. The web application uses the **saved ML model** for inference — not an external AI API.

---

*Developed as a Final Year Project. For educational purposes only. Not a clinical diagnostic tool.*
