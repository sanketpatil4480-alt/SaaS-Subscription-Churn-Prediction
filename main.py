import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Load prepared dataset
df = pd.read_csv("data/ml_ready_churn.csv")

# Separate input and output
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

# Save model performance metrics
import json

metrics = {
    "Accuracy": round(accuracy * 100, 2),
    "Precision": round(precision * 100, 2),
    "Recall": round(recall * 100, 2)
}

with open("reports/model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Model metrics saved successfully!")

print("Model Training Completed!")

print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("Model Precision:", round(precision * 100, 2), "%")
print("Model Recall:", round(recall * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Save confusion matrix chart
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot(cmap="Blues")
plt.title("Customer Churn Confusion Matrix")
plt.savefig("reports/confusion_matrix.png")
plt.close()

print("\nConfusion Matrix chart saved successfully!")

# Save trained model
with open("models/churn_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save training columns for future predictions
with open("models/model_columns.pkl", "wb") as file:
    pickle.dump(X.columns.tolist(), file)

print("\nModel saved successfully!")