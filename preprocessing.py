"""
Data preprocessing pipeline — documented steps for graduation project report.

Steps:
  1. Missing value handling (? → NaN, drop or impute)
  2. Categorical encoding (LabelEncoder)
  3. Feature selection (SelectKBest + mutual information)
  4. Train/test split (caller) → StandardScaler applied in ml_common.evaluate_and_save
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import LabelEncoder


@dataclass
class PreprocessConfig:
    condition: str
    target_col: str | None = None
    target_fn: Callable[[pd.DataFrame], pd.Series] | None = None
    drop_cols: list[str] = field(default_factory=list)
    cat_cols: list[str] = field(default_factory=list)
    numeric_cols: list[str] | None = None
    feature_selection_k: int | None = None  # None = use all features
    min_features: int = 5


def _missing_report(df: pd.DataFrame) -> dict:
    miss = df.isnull().sum()
    return {
        'total_missing_cells': int(miss.sum()),
        'columns_with_missing': {
            col: int(cnt) for col, cnt in miss.items() if cnt > 0
        },
    }


def apply_preprocessing(df_raw: pd.DataFrame, config: PreprocessConfig) -> tuple:
    """
    Returns (X, y, feature_names, le_dict, preprocess_report, selector)
    """
    report = {
        'condition': config.condition,
        'steps': [],
        'raw_shape': list(df_raw.shape),
    }

    df = df_raw.copy()
    df.replace('?', np.nan, inplace=True)
    df.replace('', np.nan, inplace=True)

    report['missing_before'] = _missing_report(df)
    report['steps'].append({
        'step': 1,
        'name': 'Missing value handling',
        'action': 'Replace "?" with NaN; drop rows with missing target / required fields',
    })

    if config.target_fn is not None:
        df['target'] = config.target_fn(df)
    elif config.target_col and config.target_col in df.columns:
        df['target'] = df[config.target_col]
    else:
        raise ValueError('Provide target_col or target_fn in PreprocessConfig')

    for col in config.drop_cols:
        if col in df.columns and col != 'target':
            df.drop(columns=[col], inplace=True)

    if config.numeric_cols:
        for col in config.numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

    before_drop = len(df)
    df.dropna(inplace=True)
    report['rows_dropped_missing'] = before_drop - len(df)
    report['missing_after'] = _missing_report(df)

    le_dict = {}
    encoded = []
    for col in config.cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le
            encoded.append(col)

    report['steps'].append({
        'step': 2,
        'name': 'Categorical encoding',
        'method': 'sklearn.preprocessing.LabelEncoder',
        'columns_encoded': encoded,
    })

    feature_cols = [c for c in df.columns if c != 'target']
    X = df[feature_cols].copy()
    y = df['target'].astype(int)

    report['class_distribution'] = {
        str(k): int(v) for k, v in y.value_counts().to_dict().items()
    }
    report['shape_after_cleaning'] = list(X.shape)

    selector = None
    selected_features = feature_cols.copy()

    k = config.feature_selection_k
    if k is None:
        k = min(len(feature_cols), max(config.min_features, len(feature_cols)))

    if len(feature_cols) > k:
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
        selector.fit(X, y)
        mask = selector.get_support()
        selected_features = [f for f, m in zip(feature_cols, mask) if m]
        scores = dict(zip(feature_cols, selector.scores_.round(4).tolist()))
        X = X[selected_features]

        report['steps'].append({
            'step': 3,
            'name': 'Feature selection',
            'method': 'SelectKBest(mutual_info_classif)',
            'features_before': len(feature_cols),
            'features_after': len(selected_features),
            'selected_features': selected_features,
            'top_scores': dict(
                sorted(scores.items(), key=lambda x: x[1], reverse=True)[:15]
            ),
        })
    else:
        report['steps'].append({
            'step': 3,
            'name': 'Feature selection',
            'method': 'All features retained (count <= k threshold)',
            'selected_features': selected_features,
        })

    report['steps'].append({
        'step': 4,
        'name': 'Normalization / scaling',
        'method': 'StandardScaler (zero mean, unit variance)',
        'note': 'Fitted on training split inside evaluate_and_save()',
    })

    report['final_feature_count'] = len(selected_features)
    report['final_sample_count'] = len(X)

    return X, y, selected_features, le_dict, report, selector


def save_preprocess_report(report: dict, path: str):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"[INFO] Preprocessing report → {path}")
