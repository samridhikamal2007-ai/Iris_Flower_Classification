# tests/test_iris.py
# Unit tests for the Iris Classification project
# Run: pytest tests/test_iris.py -v
# QSkill Internship Task 1 - Iris Flower Classification

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from sklearn.datasets import load_iris

from load_data  import load_and_explore
from preprocess import preprocess
from train      import train_models
from evaluate   import evaluate_models



# ── Fixtures ──────────────────────────────────────────────────
@pytest.fixture(scope="module")
def df():
    return load_and_explore()

@pytest.fixture(scope="module")
def splits(df):
    return preprocess(df)

@pytest.fixture(scope="module")
def models(splits):
    X_train, _, y_train, _ = splits
    return train_models(X_train, y_train)


# ── Dataset tests ──────────────────────────────────────────────
def test_dataset_shape(df):
    assert df.shape == (150, 6)

def test_no_missing_values(df):
    assert df.isnull().sum().sum() == 0

def test_three_classes(df):
    assert df["species"].nunique() == 3

def test_balanced_classes(df):
    counts = df["species"].value_counts()
    assert all(counts == 50)


# ── Preprocessing tests ────────────────────────────────────────
def test_split_sizes(splits):
    X_train, X_test, y_train, y_test = splits
    assert len(X_train) == 120
    assert len(X_test)  == 30

def test_four_features(splits):
    X_train, X_test, _, _ = splits
    assert X_train.shape[1] == 4
    assert X_test.shape[1]  == 4


# ── Model tests ────────────────────────────────────────────────
def test_three_models_returned(models):
    assert len(models) == 3

def test_model_names(models):
    expected = {"Logistic Regression", "K-Nearest Neighbors", "Decision Tree"}
    assert set(models.keys()) == expected

def test_all_models_above_90_percent(splits, models):
    _, X_test, _, y_test = splits
    from sklearn.metrics import accuracy_score
    for name, model in models.items():
        acc = accuracy_score(y_test, model.predict(X_test))
        assert acc >= 0.90, f"{name} accuracy {acc:.2f} below 90%"
