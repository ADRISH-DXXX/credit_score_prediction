import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# import your preprocessing function
from utils.preprocess import load_and_prepare


def main():
    print("🚀 Loading and preparing data...")

    # Load dataset
    X, y, le = load_and_prepare("data/credit_data.csv")

    print(f"Dataset shape: {X.shape}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("🌳 Training Random Forest model...")

    # Create model
    model = RandomForestClassifier(
    n_estimators=300,      # more trees = better learning
    max_depth=None,        # allow deeper patterns
    min_samples_split=5,   # prevents overfitting
    min_samples_leaf=2,    # smoother predictions
    random_state=42,
    n_jobs=-1
)

    # Train
    model.fit(X_train, y_train)

    print("✅ Model training completed!")

    # ===============================
    # 📊 MODEL EVALUATION
    # ===============================
    print("\n📊 Evaluating model...")

    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model Accuracy: {acc * 100:.2f}%")

    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    print("\n🔢 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # ===============================
    # 💾 SAVE MODEL
    # ===============================
    joblib.dump(model, "model/credit_model.pkl")
    joblib.dump(le, "model/label_encoder.pkl")

    print("\n💾 Model and encoder saved successfully!")


# Entry point
if __name__ == "__main__":
    main()