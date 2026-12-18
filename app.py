
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------
# 1. Project file paths
# ---------------------------------------

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "best_model.joblib"
META_PATH = ROOT / "model_metadata.json"


# ---------------------------------------
# 2. Streamlit page configuration
# ---------------------------------------

st.set_page_config(
    page_title="Intelligent Fraud Detection",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 Intelligent Fraud Detection & Risk Analysis")

st.write(
    "This application uses a trained Machine Learning model "
    "to identify potentially fraudulent transactions."
)


# ---------------------------------------
# 3. Check model files
# ---------------------------------------

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not META_PATH.exists():
    st.error(f"Metadata file not found: {META_PATH}")
    st.stop()


# ---------------------------------------
# 4. Load trained model and metadata
# ---------------------------------------

@st.cache_resource
def load_artifacts():

    model = joblib.load(MODEL_PATH)

    with open(META_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


try:
    model, metadata = load_artifacts()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


features = metadata["feature_columns"]
threshold = float(metadata["threshold"])

st.success("Machine Learning model loaded successfully!")

st.info(
    f"Selected Model: {metadata['selected_model']} | "
    f"Decision Threshold: {threshold:.4f}"
)


# ---------------------------------------
# 5. Upload transaction dataset
# ---------------------------------------

st.header("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing transaction details",
    type=["csv"]
)


# ---------------------------------------
# 6. Fraud prediction
# ---------------------------------------

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset Preview")
        st.dataframe(data.head(), use_container_width=True)

        # Check required columns
        missing_columns = [
            column for column in features
            if column not in data.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

            st.stop()

        # Select and convert model features
        X = data[features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Check missing or invalid values
        if X.isna().any().any():

            st.error(
                "The uploaded dataset contains missing "
                "or non-numeric feature values."
            )

            st.stop()

        # Generate fraud probabilities
        probabilities = model.predict_proba(X)[:, 1]

        # Apply decision threshold
        predictions = (
            probabilities >= threshold
        ).astype(int)

        # Create prediction results
        results = data.copy()

        results["Fraud_Probability"] = probabilities

        results["Fraud_Prediction"] = predictions

        results["Risk_Level"] = pd.cut(
            probabilities,
            bins=[-0.001, 0.30, 0.70, 1.001],
            labels=["Low", "Medium", "High"]
        ).astype(str)


        # ---------------------------------------
        # 7. Display prediction summary
        # ---------------------------------------

        st.header("Fraud Detection Summary")

        total_transactions = len(results)

        fraud_count = int(predictions.sum())

        genuine_count = int(
            (predictions == 0).sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Transactions",
            f"{total_transactions:,}"
        )

        col2.metric(
            "Potential Fraud",
            f"{fraud_count:,}"
        )

        col3.metric(
            "Genuine Transactions",
            f"{genuine_count:,}"
        )


        # ---------------------------------------
        # 8. Display prediction results
        # ---------------------------------------

        st.subheader("Transaction Prediction Results")

        st.dataframe(
            results,
            use_container_width=True
        )


        # ---------------------------------------
        # 9. Risk distribution
        # ---------------------------------------

        st.subheader("Transaction Risk Distribution")

        risk_counts = (
            results["Risk_Level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
        )

        st.bar_chart(risk_counts)


        # ---------------------------------------
        # 10. Download prediction results
        # ---------------------------------------

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Fraud Prediction Results",
            data=csv_data,
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )

    except Exception as error:

        st.error(
            f"An error occurred while processing the dataset: {error}"
        )


else:

    st.info(
        "Please upload a transaction CSV file to generate predictions."
    )


# ---------------------------------------
# 11. Project information
# ---------------------------------------

with st.expander("About This Project"):

    st.write("""
    **Project:** Intelligent Fraud Detection & Risk Analysis

    **Technologies Used:**
    - Python
    - Machine Learning
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit

    **Main Features:**
    - Transaction data upload
    - Machine Learning-based fraud prediction
    - Fraud probability calculation
    - Low, Medium and High risk classification
    - Prediction result visualization
    - Downloadable prediction report
    """)


st.warning(
    "Educational prototype only. Predictions may be incorrect "
    "and should not be used as the sole basis for real financial decisions."
)

