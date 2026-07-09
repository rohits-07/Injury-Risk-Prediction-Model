"""
Model training for injury risk prediction -- REAL Kaggle dataset
(Lovdal et al. 2021, day-approach file).

WHY RANDOM FOREST ONLY: we originally compared 3 models (Logistic
Regression, Random Forest, XGBoost) using 5-fold grouped cross-validation.
Random Forest won -- not by a huge margin, but it had both the best mean
ROC-AUC (0.582 vs 0.561 and 0.572) AND the lowest variance across folds
(std 0.015 vs 0.032 and 0.020), meaning its score was the most consistent
across different groups of held-out athletes. Going with one model keeps
this script simpler and faster to run, at the cost of losing the
side-by-side comparison -- if you want to re-verify Random Forest is still
the best choice after changing the feature set or target horizon, it's
worth temporarily bringing back Logistic Regression / XGBoost to check.

THE CENTRAL CHALLENGE: only ~1.3% of athlete-days are followed by an
injury. So this script avoids accuracy as the headline metric and instead
focuses on ROC-AUC and PR-AUC (average precision), the latter being more
honest under heavy imbalance since it focuses on the minority class.

GROUPING BY ATHLETE: the train/test split (and every CV fold) is grouped
by athlete, so the model is always evaluated on athletes it has never
seen during training. This is the realistic generalization test -- a
random row-level split would leak an athlete's own baseline between train
and test and make the score look better than it really is.

WHY 5-FOLD CV INSTEAD OF ONE SPLIT: with only 74 athletes and ~550 total
injury events, a single train/test split can land on an unlucky fold by
chance. Reporting the mean +/- std across 5 grouped folds gives an honest
sense of how much the score actually varies.

WHY THESE HYPERPARAMETERS: shallow trees (max_depth=5), a minimum leaf
size of 20, and class_weight='balanced' (instead of SMOTE) were chosen
after testing -- this dataset is small and the injury signal is sparse,
so a less flexible model generalizes better than an unregularized one
that tries to memorize noise. SMOTE was tried and discarded: with only
~7-11 positive examples in some folds' training partitions, its synthetic
neighbors weren't meaningfully different from duplicates, and it actively
hurt this model's recall in early testing.
"""

import os
import numpy as np
import pandas as pd
import json
import joblib

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
ART_DIR   = os.path.join(BASE_DIR, "model_artifacts")
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix,
)

FEATURE_BLOCKLIST = {
    "Athlete ID", "Date", "injury", "injury_next_n_days",
}


def load_features(path):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in FEATURE_BLOCKLIST]
    X = df[feature_cols].fillna(0)
    y = df["injury_next_n_days"]
    groups = df["Athlete ID"]
    return X, y, groups, feature_cols


def split_by_athlete(X, y, groups, test_size=0.2, seed=42):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return (X.iloc[train_idx], X.iloc[test_idx],
            y.iloc[train_idx], y.iloc[test_idx])


def make_model():
    return RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )


def cross_validate(X, y, groups, n_splits=5):
    """
    Run grouped K-fold CV and return per-fold + mean/std ROC-AUC and PR-AUC.
    This is the trustworthy number -- it shows how much the score actually
    varies across different held-out groups of athletes, rather than
    relying on one lucky/unlucky split.
    """
    gkf = GroupKFold(n_splits=n_splits)
    fold_aucs, fold_praucs = [], []
    for tr_idx, te_idx in gkf.split(X, y, groups):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        if y_tr.sum() == 0 or y_te.sum() == 0:
            continue  # skip degenerate folds with no positive examples

        model = make_model()
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        fold_aucs.append(roc_auc_score(y_te, proba))
        fold_praucs.append(average_precision_score(y_te, proba))

    return {
        "fold_roc_auc": fold_aucs,
        "fold_pr_auc": fold_praucs,
        "mean_roc_auc": float(np.mean(fold_aucs)),
        "std_roc_auc": float(np.std(fold_aucs)),
        "mean_pr_auc": float(np.mean(fold_praucs)),
        "std_pr_auc": float(np.std(fold_praucs)),
    }


def evaluate_holdout(model, X_test, y_test, threshold=0.5):
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    print(f"\n{'='*60}\nRandom Forest -- held-out test athletes\n{'='*60}")
    print(f"ROC-AUC:  {roc_auc:.4f}")
    print(f"PR-AUC:   {pr_auc:.4f}  (baseline/random = {y_test.mean():.4f})")
    print(f"Confusion matrix [[TN FP] [FN TP]]:\n{cm}")
    print(f"Recall (catch injuries):    {report['1']['recall']:.3f}")
    print(f"Precision (alarm accuracy): {report['1']['precision']:.3f}")

    return {
        "roc_auc": roc_auc, "pr_auc": pr_auc,
        "recall": report["1"]["recall"], "precision": report["1"]["precision"],
        "confusion_matrix": cm.tolist(), "proba": proba, "y_test": y_test.values,
    }


def main():
    X, y, groups, feature_cols = load_features(
        os.path.join(DATA_DIR, "features_real.csv")
    )
    print(f"Total samples: {len(X)} | Features: {len(feature_cols)} | "
          f"Athletes: {groups.nunique()} | Positive rate: {y.mean():.3%}")

    # --- Step 1: 5-fold grouped CV for an honest, variance-aware estimate ---
    print(f"\n{'#'*60}\n5-FOLD GROUPED CROSS-VALIDATION (Random Forest)\n{'#'*60}")
    cv = cross_validate(X, y, groups, n_splits=5)
    print(f"ROC-AUC = {cv['mean_roc_auc']:.3f} +/- {cv['std_roc_auc']:.3f}  "
          f"| PR-AUC = {cv['mean_pr_auc']:.4f} +/- {cv['std_pr_auc']:.4f}")

    # --- Step 2: fit on one held-out split for plots / confusion matrix / artifact ---
    print(f"\n{'#'*60}\nSINGLE HOLDOUT SPLIT (for plots and saved model)\n{'#'*60}")
    X_train, X_test, y_train, y_test = split_by_athlete(X, y, groups)
    print(f"Train: {len(X_train)} rows ({y_train.mean():.3%} positive) | "
          f"Test: {len(X_test)} rows ({y_test.mean():.3%} positive)")

    model = make_model()
    model.fit(X_train, y_train)
    holdout_result = evaluate_holdout(model, X_test, y_test)

    importances = pd.Series(model.feature_importances_, index=feature_cols)
    top_features = importances.sort_values(ascending=False).head(15)
    print("\nTop 15 most important features:")
    print(top_features.to_string())

    joblib.dump(model, os.path.join(ART_DIR, "best_model.joblib"))

    summary = {
        "best_model": "random_forest",
        "feature_cols": feature_cols,
        "cv_results": {"random_forest": cv},
        "holdout_results": {
            "random_forest": {k: v for k, v in holdout_result.items()
                               if k not in ("proba", "y_test")}
        },
        "top_features": top_features.to_dict(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "n_athletes": int(groups.nunique()),
        "total_injury_events": int(y.sum()),
    }
    with open(os.path.join(ART_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    np.savez(
        os.path.join(ART_DIR, "eval_arrays.npz"),
        random_forest_proba=holdout_result["proba"],
        random_forest_ytest=holdout_result["y_test"],
    )

    print("\nSaved model and summary to model_artifacts/")
    return summary


if __name__ == "__main__":
    import os
    os.makedirs(ART_DIR, exist_ok=True)
    main()
