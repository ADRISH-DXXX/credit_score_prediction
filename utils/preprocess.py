import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_prepare(path):
    print("📂 Reading dataset...")

    # Load dataset
    df = pd.read_csv(path)

    # ===============================
    # Basic cleaning
    # ===============================
    df = df.dropna().reset_index(drop=True)

    # ===============================
    # Separate features and target
    # ===============================
    if "credit_score" not in df.columns:
        raise ValueError("❌ 'credit_score' column not found in dataset!")

    X = df.drop("credit_score", axis=1)
    y = df["credit_score"]

    # ===============================
    # Encode categorical columns (auto)
    # ===============================
    X = pd.get_dummies(X, drop_first=True)

    # ===============================
    # Encode target labels
    # ===============================
    le = LabelEncoder()
    y = le.fit_transform(y)

    print(f"✅ Features shape after processing: {X.shape}")

    return X, y, le