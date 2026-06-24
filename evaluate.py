# src/evaluate.py
# Step 5: Evaluate models — accuracy, precision, and confusion matrix
# QSkill Internship Task 1 - Iris Flower Classification

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    confusion_matrix,
    classification_report,
)

SPECIES  = ["Setosa", "Versicolor", "Virginica"]
OUT_DIR  = "plots"
os.makedirs(OUT_DIR, exist_ok=True)


def evaluate_models(models: dict, X_test: np.ndarray, y_test: np.ndarray) -> None:
    """
    Evaluate every trained model and print:
      - Accuracy
      - Precision (weighted)
      - Full classification report
      - Confusion matrix (printed + saved as a plot)

    Parameters
    ----------
    models : dict of {name: fitted_model}  from train.py
    X_test : test feature array
    y_test : true labels
    """
    print("\n[ Step 5 ] Model Evaluation")
    print("=" * 50)

    for name, model in models.items():
        y_pred = model.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        cm   = confusion_matrix(y_test, y_pred)
        rpt  = classification_report(y_test, y_pred, target_names=SPECIES, zero_division=0)

        print(f"\n--- {name} ---")
        print(f"  Accuracy  : {acc:.4f}  ({acc*100:.1f}%)")
        print(f"  Precision : {prec:.4f}")
        print(f"\n  Classification Report:\n{rpt}")
        print(f"  Confusion Matrix:\n{cm}")

        # Save confusion matrix plot
        _plot_confusion_matrix(cm, name)

    print("=" * 50)
    print("\nAll models evaluated. Confusion matrix plots saved to plots/")


def _plot_confusion_matrix(cm: np.ndarray, model_name: str) -> None:
    """Save a heatmap of the confusion matrix for one model."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SPECIES,
        yticklabels=SPECIES,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted",  fontsize=11)
    ax.set_ylabel("Actual",     fontsize=11)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()

    fname = model_name.replace(" ", "_").lower() + "_cm.png"
    path  = os.path.join(OUT_DIR, fname)
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
