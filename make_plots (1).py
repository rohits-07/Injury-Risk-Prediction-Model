"""
Generates evaluation plots for the injury risk pipeline (Random Forest only):
  1. ROC curve (single holdout split)
  2. Precision-Recall curve
  3. 5-fold grouped CV bar chart with error bar (shows score variance)
  4. Feature importance bar chart
  5. Confusion matrix heatmap
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve

plt.rcParams["figure.dpi"] = 130
sns.set_style("whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ART_DIR  = os.path.join(BASE_DIR, "model_artifacts")

with open(os.path.join(ART_DIR, "summary.json")) as f:
    summary = json.load(f)

arrays = np.load(os.path.join(ART_DIR, "eval_arrays.npz"))
proba = arrays["random_forest_proba"]
y_test = arrays["random_forest_ytest"]
holdout = summary["holdout_results"]["random_forest"]
cv = summary["cv_results"]["random_forest"]

COLOR = "#DD8452"

# --- Figure 1: ROC curve ---
fig, ax = plt.subplots(figsize=(7, 6))
fpr, tpr, _ = roc_curve(y_test, proba)
ax.plot(fpr, tpr, label=f"Random Forest (AUC={holdout['roc_auc']:.3f})", color=COLOR, linewidth=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random baseline")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Injury Risk Model (held-out athletes)")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(ART_DIR, "roc_curve.png"))
plt.close(fig)

# --- Figure 2: Precision-Recall curve ---
fig, ax = plt.subplots(figsize=(7, 6))
precision, recall, _ = precision_recall_curve(y_test, proba)
ax.plot(recall, precision, label=f"Random Forest (AP={holdout['pr_auc']:.3f})", color=COLOR, linewidth=2)
baseline_rate = summary["test_positive_rate"]
ax.axhline(baseline_rate, color="k", linestyle="--", alpha=0.4, label=f"Random baseline ({baseline_rate:.3f})")
ax.set_xlabel("Recall (% of injuries caught)")
ax.set_ylabel("Precision (% of alarms that are real)")
ax.set_title("Precision-Recall Curve — Injury Risk Model (held-out athletes)")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(ART_DIR, "pr_curve.png"))
plt.close(fig)

# --- Figure 3: 5-fold grouped CV bar with error bar ---
fig, ax = plt.subplots(figsize=(5, 5.5))
ax.bar(["Random Forest"], [cv["mean_roc_auc"]], yerr=[cv["std_roc_auc"]],
       capsize=8, color=COLOR, alpha=0.85, width=0.5)
ax.axhline(0.5, color="k", linestyle="--", alpha=0.4, label="Random (AUC=0.5)")
ax.set_ylabel("ROC-AUC")
ax.set_ylim(0.4, 0.75)
ax.set_title("5-Fold Grouped CV — Mean ROC-AUC ± Std Dev\n(variance across different held-out athlete groups)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(ART_DIR, "cv_score.png"))
plt.close(fig)

# --- Figure 4: Feature importance ---
top_features = summary["top_features"]
fig, ax = plt.subplots(figsize=(8, 6))
names_f = list(top_features.keys())[:12][::-1]
vals = list(top_features.values())[:12][::-1]
ax.barh(names_f, vals, color=COLOR)
ax.set_xlabel("Importance")
ax.set_title("Top Features — Random Forest")
fig.tight_layout()
fig.savefig(os.path.join(ART_DIR, "feature_importance.png"))
plt.close(fig)

# --- Figure 5: Confusion matrix ---
cm = np.array(holdout["confusion_matrix"])
fig, ax = plt.subplots(figsize=(5.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", cbar=False,
            xticklabels=["No Injury", "Injury"], yticklabels=["No Injury", "Injury"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Random Forest (held-out athletes)")
fig.tight_layout()
fig.savefig(os.path.join(ART_DIR, "confusion_matrix.png"))
plt.close(fig)

print("Saved 5 plots to", ART_DIR)
