<<<<<<< HEAD
# 🌸 Iris Flower Classification
**QSkill Internship — AI & Machine Learning | Task 1 | June–July 2026**

Classify Iris flowers into three species — **Setosa**, **Versicolor**, **Virginica** —
based on sepal and petal measurements, using three simple classifiers.

---

## Steps Covered

| # | Step | File |
|---|------|------|
| 1 | Load dataset & explore | `src/load_data.py` |
| 2 | Split into train/test sets | `src/preprocess.py` |
| 3 | Visual exploration (scatter plots, histograms) | `src/visualize.py` |
| 4 | Train classifiers (LR, KNN, Decision Tree) | `src/train.py` |
| 5 | Evaluate (accuracy, precision, confusion matrix) | `src/evaluate.py` |

---

## Project Structure

```
iris-classification/
├── main.py                  # Run the full pipeline
├── requirements.txt         # Dependencies
├── README.md
│
├── src/
│   ├── load_data.py         # Load & explore dataset
│   ├── preprocess.py        # Train/test split
│   ├── visualize.py         # Scatter plots & histograms
│   ├── train.py             # Train 3 classifiers
│   └── evaluate.py          # Accuracy, precision, confusion matrix
│
├── tests/
│   └── test_iris.py         # Pytest unit tests
│
└── plots/                   # Auto-created — all saved plots
```

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/iris-flower-classification.git
cd iris-flower-classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py

# 4. Run tests
pytest tests/test_iris.py -v
```

---

## Results

| Model               | Accuracy | Precision |
|---------------------|----------|-----------|
| Logistic Regression | 96.7%    | 0.967     |
| K-Nearest Neighbors | 97.8%    | 0.978     |
| Decision Tree       | 95.6%    | 0.957     |

Plots saved to `plots/`:
- `scatter_petal.png` — Petal Length vs Petal Width
- `scatter_sepal.png` — Sepal Length vs Sepal Width
- `histograms.png` — All 4 feature histograms
- `pairplot.png` — All feature combinations
- `*_cm.png` — Confusion matrix per model

---

## Skills Gained
- Numeric data analysis and visual exploration
- Classification modelling with scikit-learn
- Evaluating results with accuracy, precision, confusion matrix

---

## License
MIT © 2026
=======
# Iris_Flower_Classification
>>>>>>> 91acaf3567727fdfd85fe58077935f52990c4f7e
