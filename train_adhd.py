"""
ADHD screening model — trains on data/adhd_data.csv
Target: Diagnosis_Class > 0 (ADHD) vs 0 (No ADHD)
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from ml_common import evaluate_and_save, save_category_encoders
from preprocessing import PreprocessConfig, apply_preprocessing, save_preprocess_report

DATA_PATH = 'data/adhd_data.csv'
OUTPUT_DIR = 'models/adhd'
CONDITION_KEY = 'adhd'

ADHD_CONFIG = PreprocessConfig(
    condition='ADHD',
    target_fn=lambda df: (df['Diagnosis_Class'] > 0).astype(int),
    drop_cols=['Diagnosis_Class'],
    cat_cols=['Educational_Level', 'Family_History'],
    numeric_cols=[
        'Age', 'Gender', 'Sleep_Hours', 'Daily_Activity_Hours',
        'Daily_Phone_Usage_Hours', 'Daily_Walking_Running_Hours',
        'Difficulty_Organizing_Tasks', 'Focus_Score_Video',
        'Daily_Coffee_Tea_Consumption', 'Learning_Difficulties',
        'Anxiety_Depression_Levels',
    ],
    feature_selection_k=20,
)


def main():
    print("=" * 60)
    print("  ADHD PREDICTION SYSTEM — ML TRAINING PIPELINE")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"ADHD dataset not found: {DATA_PATH}")

    print(f"\n[INFO] Loading dataset: {DATA_PATH}")
    df_raw = pd.read_csv(DATA_PATH)

    X, y, feature_names, le_dict, prep_report, selector = apply_preprocessing(
        df_raw, ADHD_CONFIG
    )
    print(f"\n[INFO] ADHD: {X.shape[0]} samples × {len(feature_names)} features (after selection)")
    print(f"  Class distribution:\n{y.value_counts(normalize=True).rename({0:'No ADHD', 1:'ADHD'}).round(3)}")

    save_preprocess_report(prep_report, f'results/{CONDITION_KEY}/preprocessing_report.json')
    save_category_encoders(le_dict, os.path.join(OUTPUT_DIR, 'category_encode.json'))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    evaluate_and_save(
        X_train, X_test, y_train, y_test, feature_names, OUTPUT_DIR,
        pos_label='ADHD', neg_label='No ADHD',
        condition_key=CONDITION_KEY,
        condition_label='ADHD',
        preprocess_report=prep_report,
        selector=selector,
    )

    print("\n" + "=" * 60)
    print("  ADHD TRAINING COMPLETE")
    print(f"  Models     : {OUTPUT_DIR}/")
    print(f"  Metrics    : results/{CONDITION_KEY}/evaluation_metrics.json")
    print(f"  Preprocess : results/{CONDITION_KEY}/preprocessing_report.json")
    print("=" * 60)


if __name__ == '__main__':
    main()
