import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load Dataset
df = pd.read_csv("data/credit_score.csv")

# Feature Engineering
df["Debt_Income_Ratio"] = df["Debt"] / df["Income"]

# Features
X = df[
    [
        "Age",
        "Income",
        "Debt",
        "Credit_History",
        "Loan_Amount",
        "Payment_History",
        "Debt_Income_Ratio",
    ]
]

# Target
y = df["Creditworthy"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)
probability = model.predict_proba(X_test)

# Evaluation
print("=" * 50)
print("Accuracy :", accuracy_score(y_test, prediction))
print("Precision:", precision_score(y_test, prediction))
print("Recall   :", recall_score(y_test, prediction))
print("F1 Score :", f1_score(y_test, prediction))
print("ROC AUC  :", roc_auc_score(y_test, probability[:, 1]))

print("\nClassification Report")
print(classification_report(y_test, prediction))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, prediction))

# Save Model
joblib.dump(model, "models/credit_model.pkl")

print("\nModel Saved Successfully!")