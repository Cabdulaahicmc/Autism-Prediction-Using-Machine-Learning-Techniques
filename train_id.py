"""
Intellectual Disability screening model — trains on data/NTELLECTUALDisability.csv
Target: Class/ASD column (1 = Intellectual Disability, 0 = No ID)
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from ml_common import evaluate_and_save, save_category_encoders
from preprocessing import PreprocessConfig, apply_preprocessing, save_preprocess_report

DATA_PATH = 'data/NTELLECTUALDisability.csv'
OUTPUT_DIR = 'models/id'
CONDITION_KEY = 'id'

ID_CONFIG = PreprocessConfig(
    condition='Intellectual Disability',
    target_col='Class/ASD',
    drop_cols=['ID', 'age_desc'],
    cat_cols=['gender', 'ethnicity', 'jaundice', 'austim', 'contry_of_res', 'used_app_before', 'relation'],
    numeric_cols=['age', 'result'] + [f'A{i}_Score' for i in range(1, 11)],
    feature_selection_k=15,
)


def main():
    print("=" * 60)
    print("  INTELLECTUAL DISABILITY — ML TRAINING PIPELINE")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"ID dataset not found: {DATA_PATH}")

    print(f"\n[INFO] Loading dataset: {DATA_PATH}")
    df_raw = pd.read_csv(DATA_PATH)

    X, y, feature_names, le_dict, prep_report, selector = apply_preprocessing(
        df_raw, ID_CONFIG
    )
    print(f"\n[INFO] ID: {X.shape[0]} samples × {len(feature_names)} features")
    print(f"  Class distribution:\n{y.value_counts(normalize=True).rename({0:'No ID', 1:'ID'}).round(3)}")

    save_preprocess_report(prep_report, f'results/{CONDITION_KEY}/preprocessing_report.json')
    save_category_encoders(le_dict, os.path.join(OUTPUT_DIR, 'category_encode.json'))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    evaluate_and_save(
        X_train, X_test, y_train, y_test, feature_names, OUTPUT_DIR,
        pos_label='ID', neg_label='No ID',
        condition_key=CONDITION_KEY,
        condition_label='Intellectual Disability (ID)',
        preprocess_report=prep_report,
        selector=selector,
    )

    print("\n" + "=" * 60)
    print("  ID TRAINING COMPLETE")
    print(f"  Models     : {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
