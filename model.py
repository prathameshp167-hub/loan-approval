"""Train the loan approval Decision Tree on synthetic data."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
EMPLOYMENT = ["Salaried", "Self-Employed", "Unemployed"]


def encode(df):
    """Build the model features, including one-hot employment status."""
    X = df[["income", "age", "credit_score", "loan_amount"]].copy()
    X["loan_to_income"] = df["loan_amount"] / df["income"]
    for status in EMPLOYMENT:
        X[status] = (df["employment"] == status).astype(int)
    return X


def train():
    rng = np.random.default_rng(42)
    n = 2000
    data = pd.DataFrame({
        "income": rng.uniform(200_000, 3_000_000, n).round(-3),
        "age": rng.integers(18, 71, n),
        "credit_score": rng.integers(300, 901, n),
        "employment": rng.choice(EMPLOYMENT, n, p=[0.6, 0.25, 0.15])})
    data["loan_amount"] = (data.income * rng.uniform(0.2, 8, n)).round(-3)

    score = (0.55 * (data.credit_score - 300) / 600
             + 0.3 * np.clip(1 - data.loan_amount / data.income / 6, 0, 1)
             + data.employment.map(dict(zip(EMPLOYMENT, [0.15, 0.09, 0]))).to_numpy()
             + rng.normal(0, 0.05, n))
    y = np.where(score > 0.55, "Approved", "Rejected")

    X_train, X_test, y_train, y_test = train_test_split(
        encode(data), y, test_size=0.2, stratify=y, random_state=42)
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix [Approved, Rejected]")
    print(confusion_matrix(y_test, y_pred, labels=["Approved", "Rejected"]))
    joblib.dump(model, MODEL_PATH)
    return model


if __name__ == "__main__":
    train()