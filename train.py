# src/train.py
# Step 4: Train simple classifiers as specified in the task:
#   - Logistic Regression
#   - K-Nearest Neighbors (KNN)
#   - Decision Tree
# QSkill Internship Task 1 - Iris Flower Classification

import numpy as np
from sklearn.linear_model    import LogisticRegression
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.tree            import DecisionTreeClassifier


def train_models(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """
    Train three classifiers on the training data.

    Parameters
    ----------
    X_train : feature array  (120 samples x 4 features)
    y_train : label array    (0 = Setosa, 1 = Versicolor, 2 = Virginica)

    Returns
    -------
    dict mapping model name → fitted model object
    """
    print("\n[ Step 4 ] Training Classifiers")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree":       DecisionTreeClassifier(max_depth=3, random_state=42),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"  ✓ {name} trained")

    return models
