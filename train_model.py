"""
=============================================================
  Autism & Related Disorders Prediction System
  Machine Learning Pipeline
  Final Year Project
=============================================================
  Dataset  : Autism Screening Dataset (UCI / Kaggle)
             https://www.kaggle.com/datasets/faizunnabi/autism-screening
  Models   : Logistic Regression, Decision Tree, Random Forest,
             SVM, KNN, Gradient Boosting, Neural Network (MLP)
  Metrics  : Accuracy, Precision, Recall, F1, ROC-AUC,
             Confusion Matrix, Cross-Validation
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import pickle
import json

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

OUTPUT_DIR = 'models/autism'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs('results/autism', exist_ok=True)
os.makedirs('plots/autism', exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. SYNTHETIC DATASET (mirrors UCI Autism Screening structure)
#    Replace with: df = pd.read_csv('autism_data.csv')
# ─────────────────────────────────────────────────────────────

def generate_synthetic_dataset(n_samples=1000, random_state=42):
    """
    Generates a synthetic dataset that mirrors the UCI Autism Screening
    Adult dataset structure. Replace this with:
        df = pd.read_csv('autism_screening.csv')
    from https://www.kaggle.com/datasets/faizunnabi/autism-screening
    """
    np.random.seed(random_state)
    n = n_samples

    asd_mask = np.random.rand(n) < 0.45   # ~45% positive class

    def asd_scores(mask, n_questions=10):
        scores = np.zeros((n, n_questions))
        for i in range(n):
            if mask[i]:
                scores[i] = np.random.binomial(1, 0.75, n_questions)
            else:
                scores[i] = np.random.binomial(1, 0.25, n_questions)
        return scores

    scores = asd_scores(asd_mask)

    age_base = np.where(asd_mask,
                        np.random.randint(5, 35, n),
                        np.random.randint(10, 60, n))

    genders      = np.random.choice(['m', 'f'], n, p=[0.65, 0.35])
    ethnicities  = np.random.choice(
        ['White-European','Asian','Black','Hispanic','Middle Eastern','Others'],
        n, p=[0.35, 0.20, 0.15, 0.10, 0.10, 0.10]
    )
    jaundice     = np.random.choice(['yes','no'], n, p=[0.20, 0.80])
    autism_famly = np.random.choice(['yes','no'], n, p=[0.30, 0.70])
    countries    = np.random.choice(
        ['United States','United Kingdom','Egypt','Australia','India',
         'Jordan','New Zealand','Canada','Brazil','UAE'],
        n
    )
    used_app     = np.random.choice(['yes','no'], n, p=[0.15, 0.85])
    relations    = np.random.choice(
        ['Self','Parent','Health care professional','Relative','Others'],
        n, p=[0.40, 0.30, 0.10, 0.10, 0.10]
    )

    df = pd.DataFrame(scores, columns=[f'A{i}_Score' for i in range(1, 11)])
    df['age']           = age_base
    df['gender']        = genders
    df['ethnicity']     = ethnicities
    df['jundice']       = jaundice
    df['austim']        = autism_famly
    df['contry_of_res'] = countries
    df['used_app_before'] = used_app
    df['result']        = scores.sum(axis=1).astype(int)
    df['relation']      = relations
    df['Class/ASD']     = np.where(asd_mask, 'YES', 'NO')

    # Add some noise to mimic real-world class boundary
    flip_idx = np.random.choice(n, size=int(n * 0.03), replace=False)
    df.loc[flip_idx, 'Class/ASD'] = df.loc[flip_idx, 'Class/ASD'].map(
        {'YES': 'NO', 'NO': 'YES'}
    )

    return df


# ─────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────────

def preprocess(df):
    print("\n[INFO] Preprocessing dataset...")
    print(f"  Shape          : {df.shape}")
    print(f"  Missing values : {df.isnull().sum().sum()}")

    df = df.copy()
    df.replace('?', np.nan, inplace=True)
    df.dropna(inplace=True)

    # Kaggle/UCI export includes age_desc (e.g. "18 and more"); it is non-numeric and
    # often constant for adult-only files, so drop it rather than scaling it.
    if 'age_desc' in df.columns:
        df.drop(columns=['age_desc'], inplace=True)

    # Encode target
    df['target'] = (df['Class/ASD'] == 'YES').astype(int)
    df.drop(columns=['Class/ASD'], inplace=True)

    # Categorical columns
    cat_cols = ['gender', 'ethnicity', 'jundice', 'austim',
                'contry_of_res', 'used_app_before', 'relation']

    le_dict = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le

    print(f"  Class distribution:\n{df['target'].value_counts(normalize=True).rename({0:'No ASD', 1:'ASD'}).round(3)}")

    feature_cols = [c for c in df.columns if c != 'target']
    X = df[feature_cols]
    y = df['target']

    return X, y, feature_cols, le_dict


def save_category_encoders(le_dict, path=f'{OUTPUT_DIR}/category_encode.json'):
    """Persist LabelEncoder classes for the web form (value = index in list)."""
    data = {k: [str(x) for x in le.classes_] for k, le in le_dict.items()}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f"[INFO] Saved {path} (use in Flask for ethnicity / country / relation dropdowns)")


# ─────────────────────────────────────────────────────────────
# 3. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────

def get_models():
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=8,
                                                       random_state=42, n_jobs=-1),
        'SVM (RBF)':           SVC(kernel='rbf', probability=True, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200,
                                                           learning_rate=0.1,
                                                           max_depth=5,
                                                           random_state=42),
        'Neural Network (MLP)': MLPClassifier(hidden_layer_sizes=(128, 64, 32),
                                               max_iter=500, random_state=42,
                                               early_stopping=True),
        'Naive Bayes':         GaussianNB(),
        'AdaBoost':            AdaBoostClassifier(n_estimators=100, random_state=42),
    }


# ─────────────────────────────────────────────────────────────
# 4. TRAIN & EVALUATE
# ─────────────────────────────────────────────────────────────

def evaluate_all_models(X_train, X_test, y_train, y_test, feature_names):
    models   = get_models()
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    results  = []
    cv       = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    roc_data = {}

    print("\n" + "="*72)
    print(f"{'Model':<25} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6} {'CV±σ':>12}")
    print("="*72)

    best_model  = None
    best_score  = 0

    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        y_prob = model.predict_proba(X_test_s)[:, 1] if hasattr(model, 'predict_proba') else None

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.0
        cv_s = cross_val_score(model, X_train_s, y_train, cv=cv, scoring='accuracy')

        from ml_common import apply_target_to_result_row
        row = {
            'Model': name, 'Accuracy': round(acc, 4),
            'Precision': round(prec, 4), 'Recall': round(rec, 4),
            'F1': round(f1, 4), 'ROC_AUC': round(auc, 4),
            'CV_Mean': round(cv_s.mean(), 4), 'CV_Std': round(cv_s.std(), 4),
            'model_obj': model, 'y_pred': y_pred, 'y_prob': y_prob
        }
        apply_target_to_result_row(row, 'autism')
        results.append(row)

        print(f"  {name:<23} {row['Accuracy']:>6.3f} {row['Precision']:>6.3f} "
              f"{row['Recall']:>6.3f} {row['F1']:>6.3f} {row['ROC_AUC']:>6.3f} "
              f"{row['CV_Mean']:.3f}±{row['CV_Std']:.3f}")

        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_data[name] = (fpr, tpr, auc)

        if f1 > best_score:
            best_score = f1
            best_model = (name, model)

    print("="*72)
    print(f"\n[BEST MODEL] {best_model[0]}  (F1 = {best_score:.4f})")

    # Save best model + scaler
    with open(f'{OUTPUT_DIR}/best_model.pkl', 'wb') as f:
        pickle.dump(best_model[1], f)
    with open(f'{OUTPUT_DIR}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(f'{OUTPUT_DIR}/feature_names.json', 'w') as f:
        json.dump(feature_names, f)
    print(f"[INFO] Saved best_model.pkl + scaler.pkl → {OUTPUT_DIR}/")

    return results, roc_data, best_model, scaler


# ─────────────────────────────────────────────────────────────
# 5. VISUALISATIONS
# ─────────────────────────────────────────────────────────────

PALETTE = {
    'green':  '#1D9E75', 'dark_green': '#0F6E56',
    'amber':  '#EF9F27', 'red': '#E24B4A',
    'blue':   '#378ADD', 'gray': '#888780',
    'teal':   '#5DCAA5', 'purple': '#7F77DD',
}

def plot_model_comparison(results):
    df = pd.DataFrame([{k: v for k, v in r.items()
                        if k not in ('model_obj','y_pred','y_prob')}
                       for r in results])
    df_sorted = df.sort_values('F1', ascending=False)

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
    x   = np.arange(len(df_sorted))
    w   = 0.13
    colors = [PALETTE['green'], PALETTE['blue'], PALETTE['amber'],
              PALETTE['red'],   PALETTE['purple']]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax.bar(x + i*w - 2*w, df_sorted[m], width=w, label=m, color=c, alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted['Model'], rotation=30, ha='right', fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Model Comparison — All Evaluation Metrics', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.axhline(0.9, color='gray', linestyle='--', linewidth=0.8, alpha=0.6, label='90% threshold')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/autism/01_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[PLOT] 01_model_comparison.png saved")


def plot_confusion_matrices(results, y_test):
    top4 = sorted(results, key=lambda r: r['F1'], reverse=True)[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, r in enumerate(top4):
        cm = confusion_matrix(y_test, r['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                    cmap='Greens', linewidths=0.5,
                    xticklabels=['No ASD', 'ASD'],
                    yticklabels=['No ASD', 'ASD'])
        tn, fp, fn, tp = cm.ravel()
        axes[i].set_title(f"{r['Model']}\n"
                          f"Acc={r['Accuracy']:.3f}  F1={r['F1']:.3f}",
                          fontsize=10, fontweight='bold')
        axes[i].set_xlabel('Predicted'); axes[i].set_ylabel('Actual')
    plt.suptitle('Confusion Matrices — Top 4 Models', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('plots/autism/02_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[PLOT] 02_confusion_matrices.png saved")


def plot_roc_curves(roc_data):
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.cm.get_cmap('tab10')
    for idx, (name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, label=f"{name}  (AUC={auc:.3f})",
                color=cmap(idx), linewidth=1.8)
    ax.plot([0,1],[0,1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curves — All Models', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/autism/03_roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[PLOT] 03_roc_curves.png saved")


def plot_feature_importance(best_model_tuple, feature_names, X_train, y_train, scaler):
    name, model = best_model_tuple
    fig, ax = plt.subplots(figsize=(10, 6))

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        # Permutation importance fallback
        from sklearn.inspection import permutation_importance
        X_s = scaler.transform(X_train)
        perm = permutation_importance(model, X_s, y_train, n_repeats=10, random_state=42)
        importances = perm.importances_mean

    idx = np.argsort(importances)[::-1]
    top_n = min(15, len(feature_names))
    idx = idx[:top_n]

    colors = [PALETTE['green'] if importances[i] > np.median(importances)
              else PALETTE['teal'] for i in idx]

    ax.barh(range(top_n), importances[idx][::-1], color=colors[::-1])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in idx[::-1]], fontsize=10)
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.set_title(f'Feature Importance — {name}', fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/autism/04_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[PLOT] 04_feature_importance.png saved")


def plot_cv_comparison(results):
    df = pd.DataFrame([{k: v for k, v in r.items()
                        if k not in ('model_obj','y_pred','y_prob')}
                       for r in results])
    df_sorted = df.sort_values('CV_Mean', ascending=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.barh(df_sorted['Model'], df_sorted['CV_Mean'],
                   color=PALETTE['green'], alpha=0.85, height=0.6)
    ax.errorbar(df_sorted['CV_Mean'], range(len(df_sorted)),
                xerr=df_sorted['CV_Std'], fmt='none',
                color='black', capsize=4, linewidth=1.5)

    for bar, val in zip(bars, df_sorted['CV_Mean']):
        ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', ha='left', fontsize=9)

    ax.set_xlabel('10-Fold Cross-Validation Accuracy', fontsize=11)
    ax.set_title('Cross-Validation Results (Mean ± Std)', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1.05)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/autism/05_cross_validation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[PLOT] 05_cross_validation.png saved")


def plot_data_distribution(df_raw):
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ASD distribution
    ax0 = fig.add_subplot(gs[0, 0])
    counts = df_raw['Class/ASD'].value_counts()
    ax0.bar(counts.index, counts.values,
            color=[PALETTE['green'], PALETTE['red']], width=0.5)
    ax0.set_title('Class Distribution', fontweight='bold')
    ax0.set_ylabel('Count')
    for i, v in enumerate(counts.values):
        ax0.text(i, v + 5, str(v), ha='center', fontsize=10)

    # Age distribution
    ax1 = fig.add_subplot(gs[0, 1])
    asd_yes = df_raw[df_raw['Class/ASD']=='YES']['age']
    asd_no  = df_raw[df_raw['Class/ASD']=='NO']['age']
    ax1.hist(asd_yes, bins=20, alpha=0.7, color=PALETTE['red'],   label='ASD')
    ax1.hist(asd_no,  bins=20, alpha=0.7, color=PALETTE['green'], label='No ASD')
    ax1.set_title('Age Distribution by Class', fontweight='bold')
    ax1.set_xlabel('Age'); ax1.legend(fontsize=8)

    # Gender
    ax2 = fig.add_subplot(gs[0, 2])
    g_data = df_raw.groupby(['gender','Class/ASD']).size().unstack(fill_value=0)
    g_data.plot(kind='bar', ax=ax2, color=[PALETTE['green'], PALETTE['red']], width=0.6)
    ax2.set_title('Gender vs ASD', fontweight='bold')
    ax2.set_xlabel(''); ax2.tick_params(axis='x', rotation=0)
    ax2.legend(title='Class', fontsize=8)

    # AQ Scores heatmap
    ax3 = fig.add_subplot(gs[1, :2])
    score_cols = [f'A{i}_Score' for i in range(1, 11)]
    means = df_raw.groupby('Class/ASD')[score_cols].mean()
    sns.heatmap(means, annot=True, fmt='.2f', ax=ax3,
                cmap='RdYlGn', linewidths=0.5, vmin=0, vmax=1)
    ax3.set_title('Mean AQ-10 Scores by Class', fontweight='bold')
    ax3.set_xlabel('Screening Question')

    # Family history
    ax4 = fig.add_subplot(gs[1, 2])
    fam_data = df_raw.groupby(['austim','Class/ASD']).size().unstack(fill_value=0)
    fam_data.plot(kind='bar', ax=ax4, color=[PALETTE['green'], PALETTE['red']], width=0.6)
    ax4.set_title('Family History vs ASD', fontweight='bold')
    ax4.set_xlabel('Family member with autism')
    ax4.tick_params(axis='x', rotation=0)
    ax4.legend(title='Class', fontsize=8)

    plt.suptitle('Dataset Exploratory Data Analysis (EDA)', fontsize=14,
                 fontweight='bold', y=1.01)
    plt.savefig('plots/autism/00_eda.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[PLOT] 00_eda.png saved")


# ─────────────────────────────────────────────────────────────
# 6. SAVE RESULTS TABLE
# ─────────────────────────────────────────────────────────────

def save_results_csv(results):
    rows = [{k: v for k, v in r.items() if k not in ('model_obj','y_pred','y_prob')}
            for r in results]
    df = pd.DataFrame(rows).sort_values('F1', ascending=False)
    df.to_csv('results/autism/model_comparison.csv', index=False)
    print("\n[INFO] results/autism/model_comparison.csv saved")
    print("\n" + df.to_string(index=False))


# ─────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  AUTISM PREDICTION SYSTEM — ML TRAINING PIPELINE")
    print("="*60)

    # ── Load / Generate Dataset ──────────────────────────────
    DATA_PATH = 'data/autism_screening.csv'
    if os.path.exists(DATA_PATH):
        print(f"\n[INFO] Loading real dataset: {DATA_PATH}")
        df_raw = pd.read_csv(DATA_PATH)
    else:
        print("\n[INFO] Dataset not found. Generating synthetic dataset.")
        print("[INFO] → Download real data from:")
        print("         https://www.kaggle.com/datasets/faizunnabi/autism-screening")
        print("         Place CSV as: data/autism_screening.csv")
        df_raw = generate_synthetic_dataset(n_samples=1200)
        df_raw.to_csv(DATA_PATH, index=False)
        print(f"[INFO] Synthetic dataset saved to {DATA_PATH}")

    print(f"\n[INFO] Dataset: {df_raw.shape[0]} samples × {df_raw.shape[1]} features")

    # ── EDA Plot ─────────────────────────────────────────────
    plot_data_distribution(df_raw)

    # ── Preprocess (missing values, encoding, feature selection) ──
    from preprocessing import PreprocessConfig, apply_preprocessing, save_preprocess_report
    from ml_common import save_evaluation_artifacts

    autism_config = PreprocessConfig(
        condition='Autism (ASD)',
        target_fn=lambda df: (df['Class/ASD'] == 'YES').astype(int),
        drop_cols=['age_desc', 'Class/ASD'],
        cat_cols=['gender', 'ethnicity', 'jundice', 'austim',
                  'contry_of_res', 'used_app_before', 'relation'],
        numeric_cols=['age', 'result'] + [f'A{i}_Score' for i in range(1, 11)],
        feature_selection_k=18,
    )
    X, y, feature_names, le_dict, prep_report, selector = apply_preprocessing(
        df_raw, autism_config
    )
    save_preprocess_report(prep_report, 'results/autism/preprocessing_report.json')
    save_category_encoders(le_dict)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ── Train & Evaluate All Models ──────────────────────────
    results, roc_data, best_model, scaler = evaluate_all_models(
        X_train, X_test, y_train, y_test, feature_names
    )

    # ── Classification Report + graduation metrics export ────
    name, model = best_model
    X_test_s = scaler.transform(X_test)
    y_pred   = model.predict(X_test_s)
    y_prob   = model.predict_proba(X_test_s)[:, 1]
    print(f"\n[CLASSIFICATION REPORT] {name}")
    print(classification_report(y_test, y_pred, target_names=['No ASD', 'ASD']))

    save_evaluation_artifacts(
        condition_key='autism',
        condition_label='Autism (ASD)',
        best_name=name,
        model=model,
        scaler=scaler,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        feature_names=feature_names,
        results_dir='results/autism',
        plots_dir='plots/autism',
        train_samples=X_train.shape[0],
        neg_label='No ASD',
        pos_label='ASD',
        preprocess_report=prep_report,
    )

    # ── Plots ─────────────────────────────────────────────────
    plot_model_comparison(results)
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(roc_data)
    plot_feature_importance(best_model, feature_names, X_train, y_train, scaler)
    plot_cv_comparison(results)

    # ── Save Results ──────────────────────────────────────────
    save_results_csv(results)

    print("\n" + "="*60)
    print("  TRAINING COMPLETE")
    print(f"  Best Model : {name}")
    print("  Plots      : plots/autism/")
    print(f"  Models     : {OUTPUT_DIR}/best_model.pkl + scaler.pkl")
    print("  Results    : results/autism/model_comparison.csv")
    print("="*60)


if __name__ == '__main__':
    main()
