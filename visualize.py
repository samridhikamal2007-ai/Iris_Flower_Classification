# src/visualize.py
# Step 3: Explore the dataset visually — scatter plots and histograms
# QSkill Internship Task 1 - Iris Flower Classification

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

COLORS  = ["#3B82F6", "#10B981", "#F59E0B"]   # blue, green, amber
SPECIES = ["Setosa", "Versicolor", "Virginica"]
OUT_DIR = "plots"

os.makedirs(OUT_DIR, exist_ok=True)


def plot_scatter(df: pd.DataFrame) -> None:
    """
    Scatter plot: Petal Length vs Petal Width, coloured by species.
    Petals are the most discriminating features.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for cls, name, color in zip([0, 1, 2], SPECIES, COLORS):
        mask = df["species"] == cls
        ax.scatter(
            df.loc[mask, "petal length (cm)"],
            df.loc[mask, "petal width (cm)"],
            label=name, color=color, alpha=0.8, edgecolors="white", s=60
        )

    ax.set_xlabel("Petal Length (cm)", fontsize=11)
    ax.set_ylabel("Petal Width (cm)",  fontsize=11)
    ax.set_title("Petal Length vs Petal Width by Species", fontsize=13, fontweight="bold")
    ax.legend(title="Species")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "scatter_petal.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_scatter_sepal(df: pd.DataFrame) -> None:
    """
    Scatter plot: Sepal Length vs Sepal Width, coloured by species.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for cls, name, color in zip([0, 1, 2], SPECIES, COLORS):
        mask = df["species"] == cls
        ax.scatter(
            df.loc[mask, "sepal length (cm)"],
            df.loc[mask, "sepal width (cm)"],
            label=name, color=color, alpha=0.8, edgecolors="white", s=60
        )

    ax.set_xlabel("Sepal Length (cm)", fontsize=11)
    ax.set_ylabel("Sepal Width (cm)",  fontsize=11)
    ax.set_title("Sepal Length vs Sepal Width by Species", fontsize=13, fontweight="bold")
    ax.legend(title="Species")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "scatter_sepal.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_histograms(df: pd.DataFrame) -> None:
    """
    Histograms for all 4 features, one colour per species.
    """
    features = [
        "sepal length (cm)", "sepal width (cm)",
        "petal length (cm)", "petal width (cm)"
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        for cls, name, color in zip([0, 1, 2], SPECIES, COLORS):
            axes[i].hist(
                df.loc[df["species"] == cls, feat],
                bins=15, alpha=0.6, label=name, color=color
            )
        axes[i].set_title(feat, fontweight="bold")
        axes[i].set_xlabel("cm")
        axes[i].set_ylabel("Count")
        axes[i].legend(fontsize=8)

    fig.suptitle("Feature Histograms by Species", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "histograms.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_pairplot(df: pd.DataFrame) -> None:
    """
    Seaborn pair plot — all feature combinations at once.
    """
    plot_df = df.drop("species", axis=1).copy()
    g = sns.pairplot(
        plot_df,
        hue="species_name",
        palette=dict(zip(SPECIES, COLORS)),
        diag_kind="kde",
        plot_kws={"alpha": 0.6}
    )
    g.fig.suptitle("Pair Plot — All Feature Combinations", y=1.02,
                   fontsize=13, fontweight="bold")
    path = os.path.join(OUT_DIR, "pairplot.png")
    g.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_all(df: pd.DataFrame) -> None:
    """Generate and save all visualizations."""
    print("\n[ Step 3 ] Generating Visualizations")
    plot_scatter(df)
    plot_scatter_sepal(df)
    plot_histograms(df)
    plot_pairplot(df)
