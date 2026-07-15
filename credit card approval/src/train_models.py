"""
train_models.py
---------------
Trains four classifiers on the credit approval dataset:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. XGBoost
Uses 5-fold StratifiedKFold CV for evaluation and saves the best model.
"""

import os
import sys
import json
import warnings
import numpy as np
import joblib

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score, roc_auc_score)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_preprocessing import load_and_preprocess

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Model definitions & hyperparameter grids ─────────────────────────────────
MODELS = {
    "Logistic Regression": {
        "estimator": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "C":       [0.01, 0.1, 1.0, 10.0],
            "solver":  ["lbfgs", "liblinear"],
            "penalty": ["l2"]
        }
    },
    "Decision Tree": {
        "estimator": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth":        [3, 5, 7, None],
            "min_samples_split":[2, 5, 10],
            "criterion":        ["gini", "entropy"]
        }
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth":    [5, 10, None],
            "max_features": ["sqrt", "log2"]
        }
    },
    "XGBoost": {
        "estimator": XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            use_label_encoder=False,
            verbosity=0
        ),
        "params": {
            "n_estimators":  [50, 100, 200],
            "max_depth":     [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.3],
            "subsample":     [0.8, 1.0]
        }
    }
}


def evaluate_model(model, X_test, y_test):
    """Return a dict of test-set metrics."""
    y_pred     = model.predict(X_test)
    y_proba    = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  round(accuracy_score(y_test,  y_pred),  4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test,    y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test,        y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test,  y_proba), 4)
    }


def train_all():
    print("=" * 60)
    print("  Credit Card Approval — Model Training Pipeline")
    print("=" * 60)

    X_train, X_test, y_train, y_test, feature_cols = load_and_preprocess()

    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results   = {}
    best_name = None
    best_score = -1
    best_model = None

    for name, cfg in MODELS.items():
        print(f"\n[TRAINING] {name} ...")

        # GridSearchCV with 5-fold CV
        gs = GridSearchCV(
            cfg["estimator"],
            cfg["params"],
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0
        )
        gs.fit(X_train, y_train)
        model = gs.best_estimator_

        # CV score on train set
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

        # Test set metrics
        metrics = evaluate_model(model, X_test, y_test)
        metrics["cv_roc_auc_mean"] = round(cv_scores.mean(), 4)
        metrics["cv_roc_auc_std"]  = round(cv_scores.std(),  4)
        metrics["best_params"]     = gs.best_params_

        results[name] = metrics

        print(f"  Best Params : {gs.best_params_}")
        print(f"  CV ROC-AUC  : {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f}")
        print(f"  Test Acc    : {metrics['accuracy']:.4f}  |  F1: {metrics['f1']:.4f}  |  ROC-AUC: {metrics['roc_auc']:.4f}")

        # Save individual model
        joblib.dump(model, os.path.join(MODELS_DIR, f"{name.replace(' ', '_').lower()}_model.pkl"))

        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_name  = name
            best_model = model

    # ── Save best model ───────────────────────────────────────────────────────
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    with open(os.path.join(MODELS_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)
    with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"  ✓ Best Model : {best_name}  (ROC-AUC = {best_score:.4f})")
    print(f"  ✓ Saved      : models/best_model.pkl")
    print("=" * 60)

    return results, best_name, best_model, X_test, y_test, feature_cols


if __name__ == "__main__":
    train_all()
