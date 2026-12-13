
# ==========================================
# CREDIT SCORING MODEL
# ==========================================

# 1. Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("CREDIT SCORING MODEL STARTED")

# ==========================================
# 2. Load Dataset
# ==========================================

data = pd.read_csv("dataset/credit_data.csv")

print("\nFirst 5 Rows of Dataset:")
print(data.head())

# ==========================================
# 3. Dataset Information
# ==========================================

print("\nDataset Information:")
data.info()

print("\nDataset Shape:")
print(data.shape)

# ==========================================
# 4. Check Missing Values
# ==========================================

print("\nMissing Values:")
print(data.isnull().sum())

# ==========================================
# 5. Check Duplicate Records
# ==========================================

print("\nDuplicate Records:")
print(data.duplicated().sum())

# ==========================================
# 6. Statistical Summary
# ==========================================

print("\nStatistical Summary:")
print(data.describe())

# ==========================================
# 7. Loan Status Distribution
# ==========================================

print("\nLoan Status Distribution:")
print(data["Loan_Status"].value_counts())

# ==========================================
# 8. Data Visualization
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(x="Loan_Status", data=data)

plt.title("Credit Loan Approval Distribution")
plt.xlabel("Loan Status (0 = Rejected, 1 = Approved)")
plt.ylabel("Number of Applicants")

plt.savefig("loan_distribution.png")
plt.show()

# ==========================================
# 9. Separate Input and Output Features
# ==========================================

X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# ==========================================
# 10. Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==========================================
# 11. Feature Scaling
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nData Preprocessing Completed Successfully!")

# ==========================================
# 12. Create Machine Learning Model
# ==========================================

model = LogisticRegression()

# ==========================================
# 13. Train Model
# ==========================================

model.fit(X_train_scaled, y_train)

print("\nModel Training Completed Successfully!")

# ==========================================
# 14. Make Predictions
# ==========================================

y_pred = model.predict(X_test_scaled)

print("\nActual Loan Status:")
print(y_test.values)

print("\nPredicted Loan Status:")
print(y_pred)

# ==========================================
# 15. Model Accuracy
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# ==========================================
# 16. Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Rejected", "Approved"],
    yticklabels=["Rejected", "Approved"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Status")
plt.ylabel("Actual Status")

plt.savefig("confusion_matrix.png")
plt.show()

# ==========================================
# 17. Classification Report
# ==========================================

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# 18. Save Trained Model
# ==========================================

joblib.dump(model, "credit_model.pkl")

# Save Scaler
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved successfully!")
print("Scaler saved successfully!")

# ==========================================
# 19. Project Completed
# ==========================================

print("\nCREDIT SCORING MODEL EXECUTED SUCCESSFULLY!")
