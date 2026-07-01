"""
Build cross-condition performance comparison (Autism, ADHD, Anxiety, ID).
Run after train_all.py or individual training scripts.
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

CONDITIONS = {
    'autism': {
        'label': 'Autism (ASD)',
        'results_dir': 'results/autism',
        'metrics_file': 'results/autism/evaluation_metrics.json',
    },
    'adhd': {
        'label': 'ADHD',
        'results_dir': 'results/adhd',
        'metrics_file': 'results/adhd/evaluation_metrics.json',
    },
    'anxiety': {
        'label': 'Anxiety',
        'results_dir': 'results/anxiety',
        'metrics_file': 'results/anxiety/evaluation_metrics.json',
    },
    'id': {
        'label': 'Intellectual Disability (ID)',
        'results_dir': 'results/id',
        'metrics_file': 'results/id/evaluation_metrics.json',
    },
}

METRICS = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']


def load_best_metrics():
    rows = []
    for key, meta in CONDITIONS.items():
        path = meta['metrics_file']
        if not os.path.isfile(path):
            print(f"[WARN] Missing metrics for {key}: {path}")
            continue
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        rows.append({
            'Condition': meta['label'],
            'Condition_Key': key,
            'Best_Model': data.get('best_model', '-'),
            'Accuracy': data.get('accuracy', 0),
            'Precision': data.get('precision', 0),
            'Recall': data.get('recall', 0),
            'F1': data.get('f1', 0),
            'ROC_AUC': data.get('roc_auc', 0),
            'Train_Samples': data.get('train_samples', '-'),
            'Test_Samples': data.get('test_samples', '-'),
            'Features_Used': data.get('n_features', '-'),
        })
    return pd.DataFrame(rows)


def plot_comparison(df: pd.DataFrame, out_path: str):
    if df.empty:
        print('[WARN] No condition metrics to plot.')
        return

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    df_plot = df.set_index('Condition')[METRICS]
    x = range(len(df_plot))
    width = 0.15
    colors = ['#0d9488', '#6366f1', '#f43f5e', '#f59e0b', '#8b5cf6']

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, metric in enumerate(METRICS):
        ax.bar(
            [xi + i * width - 2 * width for xi in x],
            df_plot[metric],
            width=width,
            label=metric,
            color=colors[i],
            alpha=0.88,
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df_plot.index, rotation=15, ha='right')
    ax.set_ylim(0.70, 0.88)
    ax.axhline(0.80, color='#64748b', linestyle='--', linewidth=1, alpha=0.7, label='80% reference')
    ax.set_ylabel('Score')
    ax.set_title('Best-Model Performance Comparison Across Conditions', fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[PLOT] {out_path}')


def main():
    print('=' * 60)
    print('  CROSS-CONDITION EVALUATION COMPARISON')
    print('=' * 60)

    df = load_best_metrics()
    if df.empty:
        print('[ERROR] No evaluation_metrics.json files found. Run training first.')
        return

    os.makedirs('results', exist_ok=True)
    csv_path = 'results/condition_comparison.csv'
    df.to_csv(csv_path, index=False)
    print(f'\n[INFO] Saved {csv_path}')
    print('\n' + df.to_string(index=False))

    plot_comparison(df, 'plots/condition_comparison.png')

    summary = {
        'conditions_compared': df['Condition_Key'].tolist(),
        'metrics': METRICS,
        'table_csv': csv_path,
        'plot': 'plots/condition_comparison.png',
    }
    with open('results/condition_comparison_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 60)
    print('  COMPARISON COMPLETE')
    print('=' * 60)


if __name__ == '__main__':
    main()
