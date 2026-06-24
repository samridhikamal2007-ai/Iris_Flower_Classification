# src/load_data.py
# Step 1: Load the Iris dataset and explore it
# QSkill Internship Task 1 - Iris Flower Classification

import pandas as pd
from sklearn.datasets import load_iris


def load_and_explore() -> pd.DataFrame:
    """
    Load the Iris dataset from scikit-learn and print
    a basic exploratory summary.

    Returns
    -------
    df : pd.DataFrame
        Full dataset with feature columns + 'species' label column.
    """
    iris = load_iris()

    # Build a labelled DataFrame
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = iris.target                        # numeric: 0, 1, 2
    df["species_name"] = df["species"].map(
        {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    )

    # ── Basic exploration ──────────────────────────────────────
    print("\n[ Step 1 ] Dataset Loaded")
    print(f"  Shape   : {df.shape}  (rows x columns)")
    print(f"  Classes : Setosa=50, Versicolor=50, Virginica=50")
    print(f"\n  First 5 rows:\n{df.head()}")
    print(f"\n  Descriptive statistics:\n{df.describe().round(2)}")
    print(f"\n  Missing values: {df.isnull().sum().sum()} (none expected)")

    return df
