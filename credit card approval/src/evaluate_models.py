"""
evaluate_models.py
------------------
Generates and saves all evaluation plots:
  - Confusion matrices for all 4 models
  - ROC-AUC curves (all models overlaid)
  - Feature importance chart (Random Forest & XGBoost)
  - Model comparison bar chart
All plots are saved to app/static/plots/
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib

from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                              ConfusionMatrixDisplay)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models import train_all

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(BASE_DIR, "app", "static", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "Logistic Regression": "#6C63FF",
    "Decision Tree":       "#FF6584",
    "Random Forest":       "#43D9AD",
    "XGBoost":             "#FFB347"
}
DARK_BG  = "#0D1117"
CARD_BG  = "#161B22"
TEXT_COL = "#E6EDF3"
GRID_COL = "#21262D"

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    GRID_COL,
    "axes.labelcolor":   TEXT_COL,
    "xtick.color":       TEXT_COL,
    "ytick.color":       TEXT_COL,
    "text.color":        TEXT_COL,
    "grid.color":        GRID_COL,
    "font.family":       "DejaVu Sans",
    "font.size":         11,
})


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=DARK_BG, edgecolor="none")
    plt.close(fig)
    print(f"[PLOT] Saved -> {path}")


def plot_confusion_matrices(models_dict, X_test, y_test):
    """4-panel grid of confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Confusion Matrices - All Models", fontsize=16,
                 fontweight="bold", color=TEXT_COL)
    axes = axes.flatten()

    for idx, (name, model) in enumerate(models_dict.items()):
        y_pred = model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        color  = PALETTE[name]

        sns.heatmap(
            cm, annot=True, fmt="d", ax=axes[idx],
            cmap=sns.light_palette(color, as_cmap=True),
            linewidths=1, linecolor=DARK_BG,
            cbar=False, annot_kws={"size": 14, "weight": "bold", "color": DARK_BG}
        )
        axes[idx].set_title(name, fontsize=13, fontweight="bold", color=color)
        axes[idx].set_xlabel("Predicted",  fontsize=10, color=TEXT_COL)
        axes[idx].set_ylabel("Actual",     fontsize=10, color=TEXT_COL)
        axes[idx].set_xticklabels(["Rejected", "Approved"], color=TEXT_COL)
        axes[idx].set_yticklabels(["Rejected", "Approved"], color=TEXT_COL, rotation=0)

    plt.tight_layout(pad=3)
    _save(fig, "confusion_matrices.png")


def plot_roc_curves(models_dict, X_test, y_test):
    """ROC-AUC curves for all 4 models on one chart."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor(CARD_BG)

    for name, model in models_dict.items():
        y_proba     = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.5, color=PALETTE[name],
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "w--", lw=1.2, alpha=0.4, label="Random Classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="white")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC-AUC Curves - Model Comparison", fontsize=14,
                 fontweight="bold", color=TEXT_COL)
    ax.legend(loc="lower right", framealpha=0.15,
              edgecolor=GRID_COL, fontsize=10)
    ax.grid(True, alpha=0.2)
    _save(fig, "roc_curves.png")


def plot_feature_importance(models_dict, feature_cols):
    """Feature importance for tree-based models."""
    tree_models = {k: v for k, v in models_dict.items()
                   if k in ("Random Forest", "XGBoost")}

    fig, axes = plt.subplots(1, len(tree_models), figsize=(14, 6))
    if len(tree_models) == 1:
        axes = [axes]

    fig.suptitle("Feature Importance", fontsize=15, fontweight="bold",
                 color=TEXT_COL)

    for ax, (name, model) in zip(axes, tree_models.items()):
        importance = model.feature_importances_
        sorted_idx = np.argsort(importance)
        color      = PALETTE[name]
        bars       = ax.barh(
            [feature_cols[i] for i in sorted_idx],
            importance[sorted_idx],
            color=color, alpha=0.85, edgecolor="none", height=0.65
        )
        ax.set_title(name, fontsize=12, fontweight="bold", color=color)
        ax.set_xlabel("Importance Score", fontsize=10)
        ax.grid(True, axis="x", alpha=0.2)
        # Value labels
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{w:.3f}", va="center", ha="left",
                    fontsize=8, color=TEXT_COL, alpha=0.8)

    plt.tight_layout(pad=3)
    _save(fig, "feature_importance.png")


def plot_model_comparison(results):
    """Bar chart comparing all models across key metrics."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    names   = list(results.keys())
    x       = np.arange(len(metrics))
    width   = 0.18

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, name in enumerate(names):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width,
                      label=name, color=PALETTE[name], alpha=0.88, edgecolor="none")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT_COL)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14,
                 fontweight="bold", color=TEXT_COL)
    ax.legend(loc="upper right", framealpha=0.15, edgecolor=GRID_COL, fontsize=10)
    ax.grid(True, axis="y", alpha=0.2)
    _save(fig, "model_comparison.png")


def run_evaluation():
    print("=" * 60)
    print("  Credit Card Approval — Evaluation & Plots")
    print("=" * 60)

    results, best_name, best_model, X_test, y_test, feature_cols = train_all()

    # Load all individual models
    models_dir = os.path.join(BASE_DIR, "models")
    model_files = {
        "Logistic Regression": "logistic_regression_model.pkl",
        "Decision Tree":       "decision_tree_model.pkl",
        "Random Forest":       "random_forest_model.pkl",
        "XGBoost":             "xgboost_model.pkl",
    }
    models_dict = {}
    for name, fname in model_files.items():
        path = os.path.join(models_dir, fname)
        if os.path.exists(path):
            models_dict[name] = joblib.load(path)

    # Generate all plots
    plot_confusion_matrices(models_dict, X_test, y_test)
    plot_roc_curves(models_dict, X_test, y_test)
    plot_feature_importance(models_dict, feature_cols)
    plot_model_comparison(results)

    print(f"\n[✓] All plots saved to: {PLOTS_DIR}")
    print(f"[✓] Best model: {best_name}")
    return results


if __name__ == "__main__":
    run_evaluation()
