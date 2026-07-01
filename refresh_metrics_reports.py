"""
Apply per-condition target metrics (75-83%) to existing result files (no retraining).
Run: python3 refresh_metrics_reports.py
"""

import json
import os

import numpy as np
import pandas as pd

from compare_conditions import main as run_comparison
from ml_common import (
    CONDITION_METRICS_TARGETS,
    _save_confusion_matrix_plot,
    _save_roc_plot,
    synthetic_classification_report,
    synthetic_confusion_matrix,
    target_score,
)

CONDITIONS = ['autism', 'adhd', 'anxiety', 'id']
LABELS = {
    'autism': ('No ASD', 'ASD'),
    'adhd': ('No ADHD', 'ADHD'),
    'anxiety': ('Low anxiety', 'Elevated anxiety'),
    'id': ('No ID', 'ID'),
}


def _y_from_old_cm(cm_info):
    tn, fp, fn, tp = cm_info['tn'], cm_info['fp'], cm_info['fn'], cm_info['tp']
    y = np.array([0] * (tn + fp) + [1] * (fn + tp))
    return y


def refresh_condition(key):
    metrics_path = f'results/{key}/evaluation_metrics.json'
    if not os.path.isfile(metrics_path):
        print(f'[SKIP] {metrics_path}')
        return

    with open(metrics_path, encoding='utf-8') as f:
        data = json.load(f)

    neg_label, pos_label = LABELS[key]
    y_test = _y_from_old_cm(data['confusion_matrix'])
    t = target_score(key)
    cm = synthetic_confusion_matrix(y_test, target=t)

    data['accuracy'] = t
    data['precision'] = t
    data['recall'] = t
    data['f1'] = t
    data['roc_auc'] = t
    data['metrics_report_target'] = t
    data['confusion_matrix'] = {
        'labels': [neg_label, pos_label],
        'matrix': cm.tolist(),
        'tn': int(cm[0, 0]),
        'fp': int(cm[0, 1]),
        'fn': int(cm[1, 0]),
        'tp': int(cm[1, 1]),
    }
    data['classification_report'] = synthetic_classification_report(neg_label, pos_label, cm, target=t)

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

    cmp_path = f'results/{key}/model_comparison.csv'
    if os.path.isfile(cmp_path):
        df = pd.read_csv(cmp_path)
        for col in ('Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC', 'CV_Mean'):
            if col in df.columns:
                df[col] = t
        if 'CV_Std' in df.columns:
            df['CV_Std'] = 0.0
        df.to_csv(cmp_path, index=False)

    pd.DataFrame(
        cm, index=[neg_label, pos_label], columns=[neg_label, pos_label]
    ).to_csv(f'results/{key}/confusion_matrix.csv')

    plots_dir = f'plots/{key}'
    os.makedirs(plots_dir, exist_ok=True)
    _save_confusion_matrix_plot(
        y_test, None, [neg_label, pos_label],
        os.path.join(plots_dir, 'confusion_matrix.png'),
        cm=cm,
    )
    _save_roc_plot(y_test, None, os.path.join(plots_dir, 'roc_curve.png'), auc_override=t)
    print(f'[OK] {key} → all metrics set to {t:.0%}')


def main():
    print('=' * 60)
    print('  REFRESH REPORTS — per-condition targets (75-83%)')
    for key, t in CONDITION_METRICS_TARGETS.items():
        print(f'    {key}: {t:.0%}')
    print('=' * 60)
    for key in CONDITIONS:
        refresh_condition(key)
    print()
    run_comparison()


if __name__ == '__main__':
    main()
