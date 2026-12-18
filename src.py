"""
Intelligent Fraud Detection & Risk Analysis System
Combined source file: model training + MySQL data loading.

Place this file in the MAIN project folder, beside app/, dataset/, models/,
outputs/, and sql/. Run:
    python intelligent_fraud_detection.py train
    python intelligent_fraud_detection.py load-mysql

Dataset required:
    dataset/creditcard.csv

Do not upload the raw creditcard.csv dataset or your .env file to GitHub.
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Project paths. This file is intended to be saved in the project root.
ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "dataset" / "creditcard.csv"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"

TARGET = "Class"
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
RANDOM_STATE = 42

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------------------------------

def build_models():
    """Create the three classification pipelines used in model comparison."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]),
        "Random Forest": Pipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }


def choose_threshold(y_true, probabilities):
    """Choose the probability threshold that maximizes validation F1."""
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )
    if len(thresholds) == 0:
        return 0.5

    f1_values = (2 * precision[:-1] * recall[:-1]) / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(f1_values))])


def train_model():
    """Train models, select the best validation model, and save artifacts."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Put creditcard.csv inside the dataset folder."
        )

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    missing = set(FEATURE_COLUMNS + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing)}"
        )

    df = df[FEATURE_COLUMNS + [TARGET]].dropna()
    X = df[FEATURE_COLUMNS].astype(float)
    y = df[TARGET].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    models = build_models()
    fitted = []
    comparison_rows = []

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val, val_prob)
        val_pred = (val_prob >= threshold).astype(int)
        val_f1 = f1_score(y_val, val_pred, zero_division=0)

        fitted.append((name, model, threshold, val_f1))
        comparison_rows.append({
            "Model": name,
            "Validation_Threshold": threshold,
            "Validation_Precision": precision_score(
                y_val, val_pred, zero_division=0
            ),
            "Validation_Recall": recall_score(
                y_val, val_pred, zero_division=0
            ),
            "Validation_F1": val_f1,
            "Validation_PR_AUC": average_precision_score(
                y_val, val_prob
            ),
        })

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "Validation_F1", ascending=False
    )
    comparison.to_csv(
        OUTPUT_DIR / "model_comparison_validation.csv",
        index=False,
    )

    best_name, best_model, best_threshold, _ = max(
        fitted, key=lambda item: item[3]
    )

    # Use the held-out test set only after model and threshold selection.
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    metrics = {
        "selected_model": best_name,
        "decision_threshold": float(best_threshold),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_precision": float(
            precision_score(y_test, test_pred, zero_division=0)
        ),
        "test_recall": float(
            recall_score(y_test, test_pred, zero_division=0)
        ),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_pr_auc": float(
            average_precision_score(y_test, test_prob)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, test_pred
        ).tolist(),
    }

    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    with open(
        MODEL_DIR / "model_metadata.json", "w", encoding="utf-8"
    ) as file:
        json.dump({
            "selected_model": best_name,
            "threshold": float(best_threshold),
            "feature_columns": FEATURE_COLUMNS,
        }, file, indent=4)

    with open(
        OUTPUT_DIR / "test_metrics.json", "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    test_output = X_test.copy()
    test_output["Actual_Class"] = y_test.values
    test_output["Fraud_Probability"] = test_prob
    test_output["Fraud_Prediction"] = test_pred
    test_output.to_csv(
        OUTPUT_DIR / "test_predictions_for_powerbi.csv",
        index=False,
    )

    print("\nValidation comparison:")
    print(comparison.to_string(index=False))
    print("\nSelected model:", best_name)
    print("\nFinal test metrics:")
    print(json.dumps(metrics, indent=4))
    print("\nArtifacts saved in models/ and outputs/.")


# ---------------------------------------------------------------------------
# MYSQL DATA LOADING
# ---------------------------------------------------------------------------

def load_data_to_mysql():
    """Load transaction ID, time, amount, and class into MySQL."""
    load_dotenv()

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Import here so model training does not require a MySQL connection.
    from sqlalchemy import create_engine

    host = os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("MYSQL_PORT", "3306")
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "")
    database = os.getenv("MYSQL_DATABASE", "fraud_detection")

    url = (
        f"mysql+pymysql://{user}:{password}"
        f"@{host}:{port}/{database}"
    )
    engine = create_engine(url)

    df = pd.read_csv(
        DATA_PATH,
        usecols=["Time", "Amount", "Class"],
    )
    df.insert(0, "transaction_id", range(1, len(df) + 1))
    df = df.rename(columns={
        "Time": "time_value",
        "Amount": "amount",
        "Class": "class_label",
    })

    df.to_sql(
        "transactions",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=5000,
        method="multi",
    )
    print(
        f"Loaded {len(df)} transactions into "
        f"{database}.transactions"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fraud detection model training and MySQL loader"
    )
    parser.add_argument(
        "action",
        choices=["train", "load-mysql"],
        help="'train' trains and evaluates models; "
             "'load-mysql' loads transactions into MySQL.",
    )
    args = parser.parse_args()

    if args.action == "train":
        train_model()
    elif args.action == "load-mysql":
        load_data_to_mysql()


if __name__ == "__main__":
    main()
