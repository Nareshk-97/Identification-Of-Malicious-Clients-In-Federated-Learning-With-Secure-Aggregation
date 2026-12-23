import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("malicious_clients.csv")

# 2. Separate features and labels
X = df.drop("Label", axis=1)
y = df["Label"]

# 3. Split dataset while preserving class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Initialize Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Generate predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Save trained model
joblib.dump(model, "model.pkl")

# 9. Save evaluation metrics
metrics = {
    "accuracy": float(accuracy),
    "total_samples": int(len(df)),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "label_counts": {
        str(k): int(v)
        for k, v in df["Label"].value_counts().items()
    },
    "feature_importance": {
        str(k): float(v)
        for k, v in zip(X.columns, model.feature_importances_)
    },
    "classification_report": report,
    "confusion_matrix": confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
).tolist(),

"confusion_matrix_labels": [
    str(label) for label in model.classes_
]
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nModel and metrics saved successfully.")