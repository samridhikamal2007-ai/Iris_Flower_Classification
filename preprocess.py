# src/preprocess.py
# Step 2: Preprocess the dataset — split into train and test sets
# The Iris dataset is already clean, so no extra cleaning needed.
# QSkill Internship Task 1 - Iris Flower Classification

import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Split the dataset into training and test sets.

    The Iris dataset is already clean — no missing values,
    no outliers, no encoding needed — so we go straight to splitting.

    Parameters
    ----------
    df           : DataFrame returned by load_and_explore()
    test_size    : fraction of data to hold out for testing (default 20%)
    random_state : seed for reproducibility

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    # Features (the 4 measurements) and labels (species 0/1/2)
    X = df[["sepal length (cm)", "sepal width (cm)",
            "petal length (cm)", "petal width (cm)"]].values
    y = df["species"].values

    # Stratified split → keeps class balance in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y          # ensures equal class proportions
    )

    print(f"\n[ Step 2 ] Train / Test Split")
    print(f"  Training samples : {len(X_train)}  (80%)")
    print(f"  Testing  samples : {len(X_test)}   (20%)")
    print(f"  No preprocessing needed — dataset is already clean.")

    return X_train, X_test, y_train, y_test
