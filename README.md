# Intelligent Fraud Detection & Risk Analysis System

Educational end-to-end fraud detection project using Python, SQL, scikit-learn, XGBoost and Streamlit.

## Dataset
Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and place it in `dataset/creditcard.csv`. Do not upload the dataset to GitHub.

Expected columns: `Time`, `V1`...`V28`, `Amount`, `Class`.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python src/train_model.py
streamlit run app/app.py
```

Optional MySQL loading:
1. Create the database using `sql/create_database.sql`.
2. Copy `.env.example` to `.env` and enter your MySQL credentials.
3. Run `python src/load_to_mysql.py`.

## Methodology
- Split into training, validation and test sets before resampling.
- SMOTE runs only inside the training pipeline.
- Choose the classification threshold on validation data.
- Report final metrics on the untouched test data.
- Risk predictions are educational indicators, not bank-grade decisions.

## GitHub
```bash
git init
git add .
git commit -m "Initial fraud detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Intelligent-Fraud-Detection-ML.git
git push -u origin main
```
