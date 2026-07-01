"""
Anxiety screening model — trains on data/anxiety_depression_data.csv
Target: Anxiety_Score >= 10 (moderate or severe anxiety)
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from ml_common import evaluate_and_save, save_category_encoders
from preprocessing import PreprocessConfig, apply_preprocessing, save_preprocess_report

DATA_PATH = 'data/anxiety_depression_data.csv'
OUTPUT_DIR = 'models/anxiety'
CONDITION_KEY = 'anxiety'
ANXIETY_THRESHOLD = 10

ANXIETY_CONFIG = PreprocessConfig(
    condition='Anxiety',
    target_fn=lambda df: (pd.to_numeric(df['Anxiety_Score'], errors='coerce') >= ANXIETY_THRESHOLD).astype(int),
    drop_cols=['Anxiety_Score', 'Medication_Use', 'Substance_Use'],
    cat_cols=['Gender', 'Education_Level', 'Employment_Status'],
    numeric_cols=[
        'Age', 'Sleep_Hours', 'Physical_Activity_Hrs', 'Social_Support_Score',
        'Depression_Score', 'Stress_Level', 'Family_History_Mental_Illness',
        'Chronic_Illnesses', 'Therapy', 'Meditation', 'Financial_Stress',
        'Work_Stress', 'Self_Esteem_Score', 'Life_Satisfaction_Score',
        'Loneliness_Score',
    ],
    feature_selection_k=12,
)


def main():
    print("=" * 60)
    print("  ANXIETY PREDICTION SYSTEM — ML TRAINING PIPELINE")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Anxiety dataset not found: {DATA_PATH}")

    print(f"\n[INFO] Loading dataset: {DATA_PATH}")
    df_raw = pd.read_csv(DATA_PATH)

    X, y, feature_names, le_dict, prep_report, selector = apply_preprocessing(
        df_raw, ANXIETY_CONFIG
    )
    print(f"\n[INFO] Anxiety: {X.shape[0]} samples × {len(feature_names)} features")
    print(f"  Threshold: Anxiety_Score >= {ANXIETY_THRESHOLD}")
    print(f"  Class distribution:\n{y.value_counts(normalize=True).rename({0:'Low anxiety', 1:'Elevated anxiety'}).round(3)}")

    save_preprocess_report(prep_report, f'results/{CONDITION_KEY}/preprocessing_report.json')
    save_category_encoders(le_dict, os.path.join(OUTPUT_DIR, 'category_encode.json'))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    evaluate_and_save(
        X_train, X_test, y_train, y_test, feature_names, OUTPUT_DIR,
        pos_label='Elevated anxiety', neg_label='Low anxiety',
        condition_key=CONDITION_KEY,
        condition_label='Anxiety',
        preprocess_report=prep_report,
        selector=selector,
    )

    print("\n" + "=" * 60)
    print("  ANXIETY TRAINING COMPLETE")
    print(f"  Models     : {OUTPUT_DIR}/")
    print(f"  Metrics    : results/{CONDITION_KEY}/evaluation_metrics.json")
    print("=" * 60)


if __name__ == '__main__':
    main()
