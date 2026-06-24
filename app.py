import streamlit as st
import numpy as np

from load_data import load_and_explore
from preprocess import preprocess
from train import train_models


st.set_page_config(page_title="Iris Classifier App", layout="wide", initial_sidebar_state="expanded")

st.title("🌸 Iris Flower Classifier")
st.write("""
**Advanced Streamlit app**

- Enter sepal/petal measurements
- Compare predictions from **Logistic Regression**, **KNN**, and **Decision Tree**
- See confidence + test evaluation (accuracy, weighted precision, confusion matrix)
""")


SPECIES_MAP = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

DEFAULTS = {
    "sepal length (cm)": 5.8,
    "sepal width (cm)": 3.0,
    "petal length (cm)": 3.8,
    "petal width (cm)": 1.2,
}

RANGES = {
    "sepal length (cm)": (4.3, 7.9),
    "sepal width (cm)": (2.0, 4.4),
    "petal length (cm)": (1.0, 6.9),
    "petal width (cm)": (0.1, 2.5),
}


@st.cache_data(show_spinner=True)
def get_data_and_models():
    df = load_and_explore()
    X_train, X_test, y_train, y_test = preprocess(df)
    models = train_models(X_train, y_train)
    return df, X_train, X_test, y_train, y_test, models


df, X_train, X_test, y_train, y_test, models = get_data_and_models()

with st.sidebar:
    st.header("Input")

    # choose model to show detailed info
    selected_model_name = st.selectbox("Detailed model", list(models.keys()), index=0)

    inputs = {}
    for fn in FEATURES:
        lo, hi = RANGES[fn]
        inputs[fn] = st.number_input(
            fn,
            min_value=float(lo),
            max_value=float(hi),
            value=float(DEFAULTS[fn]),
            step=0.01,
            format="%.2f",
        )

    st.divider()
    show_metrics = st.checkbox("Show test evaluation metrics", value=True)
    show_probs = st.checkbox("Show class probabilities (if model supports)", value=True)


X_query = np.array([[inputs[f] for f in FEATURES]], dtype=float)


def predict_with_confidence(model, X):
    pred_idx = int(model.predict(X)[0])
    confidence = None
    probs = None

    if show_probs and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        confidence = float(np.max(probs))

    return pred_idx, confidence, probs


st.subheader("Predictions")

with st.expander("3D scatter preview (interactive)", expanded=False):
    import plotly.express as px

    # Use only the first 3 features for a simple 3D view
    fig3d = px.scatter_3d(
        df,
        x="petal length (cm)",
        y="petal width (cm)",
        z="sepal length (cm)",
        color="species_name",
        title="Iris data (3D): Petal L × Petal W × Sepal L",
    )
    fig3d.update_traces(marker=dict(size=4, opacity=0.85))
    st.plotly_chart(fig3d, use_container_width=True)

cols = st.columns(3)
for i, (name, model) in enumerate(models.items()):

    pred_idx, confidence, probs = predict_with_confidence(model, X_query)
    pred_label = SPECIES_MAP.get(pred_idx, str(pred_idx))

    with cols[i]:
        st.markdown(f"**{name}**")
        st.metric("Predicted species", pred_label)
        if confidence is not None:
            st.caption(f"Confidence: {confidence*100:.1f}%")
        else:
            st.caption("Confidence: not available")


# Detailed section
st.divider()

selected_model = models[selected_model_name]
pred_idx, confidence, probs = predict_with_confidence(selected_model, X_query)

st.subheader(f"Details: {selected_model_name}")

c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Prediction", SPECIES_MAP.get(pred_idx, str(pred_idx)))
    if confidence is not None:
        st.caption(f"Top-class confidence: {confidence*100:.1f}%")

with c2:
    if probs is not None:
        st.write("Class probabilities")
        st.bar_chart(
            {
                "Setosa": [float(probs[0])],
                "Versicolor": [float(probs[1])],
                "Virginica": [float(probs[2])],
            }
        )
    else:
        st.info("This model does not expose predict_proba(), so probabilities are unavailable.")


if show_metrics:
    st.divider()
    st.subheader("Test evaluation (from current split)")

    # recompute accuracy quickly without importing evaluate.py
    from sklearn.metrics import accuracy_score, precision_score, confusion_matrix, classification_report

    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)

        st.markdown(f"### {name}")
        st.write(
            {
                "accuracy": f"{acc*100:.2f}%",
                "precision (weighted)": f"{float(prec):.4f}",
            }
        )



        cm = confusion_matrix(y_test, y_pred)
        st.caption("Confusion matrix")
        st.dataframe(cm, width="stretch")


        with st.expander("Classification report"):
            st.text(classification_report(y_test, y_pred, target_names=["Setosa", "Versicolor", "Virginica"]))


st.divider()
st.caption("App uses your existing pipeline: load_data.py → preprocess.py → train.py.")


