import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="Fraud Detection", page_icon="🔎", layout="wide")
st.title("Intelligent Fraud Detection & Risk Analysis")
st.caption("Educational machine-learning demonstration.")

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model files are missing. Run `python src/train_model.py` first.")
    st.stop()

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

model, metadata = load_artifacts()
features = metadata["feature_columns"]
threshold = float(metadata["threshold"])

st.info(f"Model: {metadata['selected_model']} | Decision threshold: {threshold:.4f}")

uploaded = st.file_uploader(
    "Upload CSV with Time, V1–V28 and Amount columns", type=["csv"]
)

if uploaded is not None:
    data = pd.read_csv(uploaded)
    missing = [col for col in features if col not in data.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()

    X = data[features].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        st.error("The uploaded file contains missing or non-numeric feature values.")
        st.stop()

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = data.copy()
    results["Fraud_Probability"] = probabilities
    results["Fraud_Prediction"] = predictions
    results["Risk_Level"] = pd.cut(
        probabilities, bins=[-0.001, 0.30, 0.70, 1.001],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    a, b, c = st.columns(3)
    a.metric("Transactions analyzed", f"{len(results):,}")
    b.metric("Predicted fraud", f"{int(predictions.sum()):,}")
    c.metric("Predicted genuine", f"{int((predictions == 0).sum()):,}")

    st.subheader("Prediction results")
    st.dataframe(results, use_container_width=True)
    st.subheader("Risk distribution")
    st.bar_chart(results["Risk_Level"].value_counts())

    st.download_button(
        "Download results",
        results.to_csv(index=False).encode("utf-8"),
        "fraud_predictions.csv",
        "text/csv"
    )
else:
    st.write("Upload a transaction CSV to generate predictions.")

st.warning(
    "Educational prototype only. Predictions may be incorrect and must not "
    "be used as the sole basis for real financial decisions."
)
