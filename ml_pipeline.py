# -*- coding: utf-8 -*-
"""
=============================================================================
 FOOTBALL INJURY RISK PREDICTION -- ML PIPELINE
=============================================================================
 Project  : Injury Risk Prediction for Football Players
 Dataset  : Synthetic Football Injuries Dataset (synthetic_football_injuries.csv)
 Target   : Predict injury occurrence (is_injured: 0 or 1)
 
 Strategy : Preprocess physical attributes and training load metrics,
            train classifiers on the binary is_injured label, and output
            evaluation results for the dashboard.
=============================================================================
"""

import os, json, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score,
                             average_precision_score, precision_recall_curve)

warnings.filterwarnings('ignore')

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "synthetic_football_injuries.csv"
OUT_DIR   = BASE_DIR / "model_output"
OUT_DIR.mkdir(exist_ok=True)
PLOTS_DIR = OUT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("  FOOTBALL INJURY RISK PREDICTION — ML PIPELINE")
print("=" * 65)

# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────
print("\n[1/8] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 2. FEATURE SELECTION & CLEANING ──────────────────────────────────────────
print("\n[2/8] Selecting & cleaning features...")

# All numerical features from the dataset (except player_id and the target is_injured)
NUMERIC_FEATS = [
    'age', 'height_cm', 'weight_kg', 'bmi', 'matches_started',
    'minutes_played', 'sprint_distance_meters', 'fatigue_index',
    'previous_injuries'
]

# Drop rows with nulls in features or target
df.dropna(subset=NUMERIC_FEATS + ['is_injured'], inplace=True)
print(f"  After dropping nulls: {df.shape[0]:,} rows")

# Target column mapping
df['injury_risk'] = df['is_injured']
df['injury_risk_label'] = df['injury_risk'].map({0: 'Not Injured', 1: 'Injured'})

dist = df['injury_risk_label'].value_counts()
print(f"  Class distribution:")
for lbl, cnt in dist.items():
    print(f"    {lbl}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

# ── 3. FEATURE ENGINEERING ────────────────────────────────────────────────────
# No complex feature engineering required as the dataset has direct physical/load metrics,
# but we document the clean feature names.
print("\n[3/8] Checking features...")
print(f"  Using {len(NUMERIC_FEATS)} numeric features: {NUMERIC_FEATS}")

# ── 4. EDA PLOTS ──────────────────────────────────────────────────────────────
print("\n[4/8] Generating EDA plots...")

plt.style.use('dark_background')
PAL = ['#22c55e', '#ef4444']  # green for Not Injured, red for Injured

# 4a. Class distribution
fig, ax = plt.subplots(figsize=(7, 4), facecolor='#0f172a')
ax.set_facecolor('#0f172a')
counts = [dist.get('Not Injured', 0), dist.get('Injured', 0)]
bars = ax.bar(['Not Injured', 'Injured'], counts,
              color=PAL, edgecolor='none', width=0.45)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f'{cnt:,}', ha='center', va='bottom', color='white', fontsize=10, fontweight='bold')
ax.set_title('Injury Status Class Distribution', color='white', fontsize=13, pad=10)
ax.tick_params(colors='#94a3b8')
for spine in ax.spines.values(): spine.set_visible(False)
ax.yaxis.grid(True, color='#1e293b', linewidth=0.8)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'class_distribution.png', dpi=120, bbox_inches='tight')
plt.close()

# 4b. Correlation heatmap of key features
corr = df[NUMERIC_FEATS + ['injury_risk']].corr()

fig, ax = plt.subplots(figsize=(8, 6), facecolor='#0f172a')
ax.set_facecolor('#0f172a')
cmap = sns.diverging_palette(240, 10, as_cmap=True)
sns.heatmap(corr, ax=ax, cmap=cmap, center=0, annot=True, fmt='.2f',
            annot_kws={'size': 8, 'color': 'white'},
            linewidths=0.5, linecolor='#1e293b',
            cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Matrix', color='white', fontsize=13, pad=10)
ax.tick_params(colors='#94a3b8', labelsize=8)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'correlation_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()

# 4c. Age distribution by class
fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor='#0f172a')
for i, (label, color) in enumerate(zip(['Not Injured', 'Injured'], PAL)):
    ax = axes[i]
    ax.set_facecolor('#0f172a')
    subset = df[df['injury_risk_label'] == label]
    ax.hist(subset['age'], bins=20, color=color, alpha=0.85, edgecolor='none')
    ax.set_title(label, color=color, fontsize=11, fontweight='bold')
    ax.set_xlabel('Age', color='#94a3b8', fontsize=9)
    ax.tick_params(colors='#94a3b8')
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.yaxis.grid(True, color='#1e293b', linewidth=0.6)
    ax.set_axisbelow(True)
fig.suptitle('Age Distribution by Injury Class', color='white', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'age_by_risk.png', dpi=120, bbox_inches='tight')
plt.close()

print("  Saved 3 EDA plots")

# ── 5. MODEL TRAINING ─────────────────────────────────────────────────────────
print("\n[5/8] Training ML models...")

X = df[NUMERIC_FEATS].copy()
y = df['injury_risk'].values

# Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

# Preprocessor - standard scaler for all features
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), NUMERIC_FEATS)
])

# Models to compare
models = {
    'Random Forest':        RandomForestClassifier(n_estimators=200, max_depth=12,
                                                   random_state=42, n_jobs=-1, class_weight='balanced'),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                       learning_rate=0.08, random_state=42),
    'Logistic Regression':  LogisticRegression(max_iter=1000, random_state=42,
                                               class_weight='balanced', C=0.5)
}

results_dict = {}
best_model_name, best_cv_ap = None, -np.inf
best_pipeline = None
best_threshold = 0.5

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in models.items():
    pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
    oof_proba = np.zeros(len(X_train))
    for train_idx, valid_idx in cv.split(X_train, y_train):
        fold_pipe = clone(pipe)
        fit_kwargs = {}
        if name == 'Gradient Boosting':
            fit_kwargs['clf__sample_weight'] = compute_sample_weight(
                class_weight='balanced', y=y_train[train_idx])
        fold_pipe.fit(X_train.iloc[train_idx], y_train[train_idx], **fit_kwargs)
        oof_proba[valid_idx] = fold_pipe.predict_proba(X_train.iloc[valid_idx])[:, 1]

    cv_ap = average_precision_score(y_train, oof_proba)
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    threshold = float(thresholds[np.argmax(f1_scores)])

    print(f"  {name:25s} | CV AP: {cv_ap:.4f} | CV best F1: {np.max(f1_scores):.4f}")
    results_dict[name] = {'cv_average_precision': float(cv_ap),
                          'cv_best_f1': float(np.max(f1_scores)),
                          'threshold': threshold}

    if cv_ap > best_cv_ap:
        best_cv_ap = cv_ap
        best_model_name = name
        best_pipeline = pipe
        best_threshold = threshold

fit_kwargs = {}
if best_model_name == 'Gradient Boosting':
    fit_kwargs['clf__sample_weight'] = compute_sample_weight(class_weight='balanced', y=y_train)
best_pipeline.fit(X_train, y_train, **fit_kwargs)
print(f"\n  [OK] Best model: {best_model_name} (CV AP: {best_cv_ap:.4f}; threshold: {best_threshold:.3f})")

# ── 6. EVALUATION ─────────────────────────────────────────────────────────────
print("\n[6/8] Evaluating best model & generating plots...")

y_proba = best_pipeline.predict_proba(X_test)
y_pred = (y_proba[:, 1] >= best_threshold).astype(int)
best_acc = accuracy_score(y_test, y_pred)

# Classification report
report = classification_report(y_test, y_pred,
                               target_names=['Not Injured', 'Injured'],
                               output_dict=True)
print(f"  Classification Report:")
print(f"    Macro F1     : {report['macro avg']['f1-score']:.4f}")
print(f"    Weighted F1  : {report['weighted avg']['f1-score']:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"  Confusion Matrix:\n{cm}")

# ROC AUC (binary)
try:
    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
    roc_fpr, roc_tpr, _ = roc_curve(y_test, y_proba[:, 1])
    print(f"  ROC AUC: {roc_auc:.4f}")
except Exception as e:
    roc_auc = None
    roc_fpr, roc_tpr = [], []
    print(f"  ROC AUC: N/A ({e})")

# Plot: Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5), facecolor='#0f172a')
ax.set_facecolor('#0f172a')
labels = ['Not Injured', 'Injured']
im = ax.imshow(cm, cmap='RdYlGn_r', aspect='auto')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                color='white', fontsize=14, fontweight='bold')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(labels, color='#94a3b8')
ax.set_yticklabels(labels, color='#94a3b8')
ax.set_xlabel('Predicted', color='#94a3b8', fontsize=10)
ax.set_ylabel('Actual', color='#94a3b8', fontsize=10)
ax.set_title(f'Confusion Matrix — {best_model_name}', color='white', fontsize=12, pad=10)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()

# Feature Importance
best_clf = best_pipeline.named_steps['clf']
all_feat_names = NUMERIC_FEATS

try:
    importances = best_clf.feature_importances_
    feat_imp = pd.Series(importances, index=all_feat_names).sort_values(ascending=False)
except AttributeError:
    feat_imp = pd.Series(np.abs(best_clf.coef_[0]) if hasattr(best_clf, 'coef_') else np.zeros(len(all_feat_names)),
                         index=all_feat_names).sort_values(ascending=False)

top_feats = feat_imp.head(15)

# Plot: Feature Importance
fig, ax = plt.subplots(figsize=(8, 6), facecolor='#0f172a')
ax.set_facecolor('#0f172a')
colors_fi = [PAL[1] if i < 3 else PAL[0] for i in range(len(top_feats))]
ax.barh(top_feats.index[::-1], top_feats.values[::-1], color=colors_fi[::-1], edgecolor='none')
ax.set_xlabel('Importance Score', color='#94a3b8', fontsize=10)
ax.set_title('Top Feature Importances', color='white', fontsize=13, pad=10)
ax.tick_params(colors='#94a3b8', labelsize=9)
for spine in ax.spines.values(): spine.set_visible(False)
ax.xaxis.grid(True, color='#1e293b', linewidth=0.6)
ax.set_axisbelow(True)

legend_elements = [mpatches.Patch(color=PAL[1], label='Top Impact Features'),
                   mpatches.Patch(color=PAL[0], label='Supporting Features')]
ax.legend(handles=legend_elements, fontsize=8, loc='lower right',
          facecolor='#1e293b', edgecolor='none', labelcolor='#94a3b8')
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()

# Plot: ROC curves
fig, ax = plt.subplots(figsize=(7, 5), facecolor='#0f172a')
ax.set_facecolor('#0f172a')
for i, (lbl, col) in enumerate(zip(['Not Injured', 'Injured'], PAL)):
    y_bin = (y_test == i).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, y_proba[:, i])
    auc_i = roc_auc_score(y_bin, y_proba[:, i])
    ax.plot(fpr, tpr, color=col, lw=2, label=f'{lbl} (AUC={auc_i:.3f})')
ax.plot([0, 1], [0, 1], '--', color='#475569', lw=1)
ax.set_xlabel('False Positive Rate', color='#94a3b8')
ax.set_ylabel('True Positive Rate', color='#94a3b8')
ax.set_title('ROC Curves (One-vs-Rest)', color='white', fontsize=13, pad=10)
ax.tick_params(colors='#94a3b8')
ax.legend(fontsize=9, facecolor='#1e293b', edgecolor='none', labelcolor='white')
for spine in ax.spines.values(): spine.set_visible(False)
ax.xaxis.grid(True, color='#1e293b', linewidth=0.6)
ax.yaxis.grid(True, color='#1e293b', linewidth=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'roc_curves.png', dpi=120, bbox_inches='tight')
plt.close()

print("  Saved 3 evaluation plots")

# ── 7. SAVE RESULTS ───────────────────────────────────────────────────────────
print("\n[7/8] Saving model & results...")

# Save model
with open(OUT_DIR / 'model.pkl', 'wb') as f:
    pickle.dump(best_pipeline, f)
print(f"  Model saved: model_output/model.pkl")

# Compute per-class ROC AUC for results.json
per_class_auc = {}
for i, lbl in enumerate(['Not Injured', 'Injured']):
    y_bin = (y_test == i).astype(int)
    per_class_auc[lbl] = float(roc_auc_score(y_bin, y_proba[:, i]))

# Build results.json
results_json = {
    "project": "Football Injury Prediction",
    "dataset": "Synthetic Football Injuries (17,000 players)",
    "best_model": best_model_name,
    "selection_metric": "cross-validated average precision (injured class)",
    "cv_average_precision": float(best_cv_ap),
    "decision_threshold": float(best_threshold),
    "test_accuracy": float(best_acc),
    "macro_f1": float(report['macro avg']['f1-score']),
    "weighted_f1": float(report['weighted avg']['f1-score']),
    "roc_auc_macro": float(roc_auc) if roc_auc else None,
    "roc_curve": {"fpr": [float(x) for x in roc_fpr],
                  "tpr": [float(x) for x in roc_tpr]},
    "per_class_auc": per_class_auc,
    "model_comparison": results_dict,
    "confusion_matrix": cm.tolist(),
    "class_names": ["Not Injured", "Injured"],
    "per_class_report": {
        "Not Injured":   {"precision": float(report['Not Injured']['precision']),
                          "recall":    float(report['Not Injured']['recall']),
                          "f1":        float(report['Not Injured']['f1-score'])},
        "Injured":       {"precision": float(report['Injured']['precision']),
                          "recall":    float(report['Injured']['recall']),
                          "f1":        float(report['Injured']['f1-score'])}
    },
    "top_features": {
        name: float(val) for name, val in top_feats.items()
    },
    "class_distribution": {
        lbl: int(cnt) for lbl, cnt in df['injury_risk_label'].value_counts().items()
    },
    "feature_descriptions": {
        "age": "Player age in years",
        "height_cm": "Player height in centimeters",
        "weight_kg": "Player weight in kilograms",
        "bmi": "Body Mass Index (BMI)",
        "matches_started": "Number of matches started",
        "minutes_played": "Total minutes played on the pitch",
        "sprint_distance_meters": "Cumulative sprint distance in meters",
        "fatigue_index": "Fatigue level index (0 to 1)",
        "previous_injuries": "Number of previous injuries"
    }
}

with open(OUT_DIR / 'results.json', 'w') as f:
    json.dump(results_json, f, indent=2)
print(f"  Results saved: model_output/results.json")

# Mirror results.json in project root
with open(BASE_DIR / 'results.json', 'w') as f:
    json.dump(results_json, f, indent=2)
print(f"  Results mirrored: results.json")

# Print summary
print("\n" + "=" * 65)
print("  PIPELINE COMPLETE")
print("=" * 65)
print(f"  Best Model    : {best_model_name}")
print(f"  Test Accuracy : {best_acc*100:.2f}%")
print(f"  Macro F1      : {float(report['macro avg']['f1-score'])*100:.2f}%")
if roc_auc:
    print(f"  ROC AUC       : {roc_auc:.4f}")
else:
    print("  ROC AUC: N/A")
print(f"  Plots saved   : model_output/plots/")
print(f"  Model saved   : model_output/model.pkl")
print(f"  Results saved : results.json")
print("=" * 65)
