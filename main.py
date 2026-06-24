# main.py
# Iris Flower Classification - QSkill Internship Task 1
# Run: python main.py

from load_data   import load_and_explore
from preprocess  import preprocess
from train       import train_models
from evaluate    import evaluate_models
from visualize   import plot_all


def main():
    print("=" * 50)
    print("  IRIS FLOWER CLASSIFICATION PIPELINE")
    print("=" * 50)

    # Step 1: Load and explore
    df = load_and_explore()

    # Step 2: Preprocess (split into train/test)
    X_train, X_test, y_train, y_test = preprocess(df)

    # Step 3: Visualize
    plot_all(df)

    # Step 4: Train classifiers
    models = train_models(X_train, y_train)

    # Step 5: Evaluate
    evaluate_models(models, X_test, y_test)

    print("\nDone! Check the plots/ folder for all visualizations.")

if __name__ == "__main__":
    main()
