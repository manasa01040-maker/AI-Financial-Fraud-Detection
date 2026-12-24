
# ==========================================
# STEP 5: RANDOM FOREST CLASSIFIER
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

print("Dataset Loaded Successfully!")

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Scale Amount and Time
scaler = StandardScaler()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

print("\nData Preprocessing Completed!")

# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 6. Train model
print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# 7. Make predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 8. Evaluate model
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_probability))

print("\nPR-AUC Score:")
print(average_precision_score(y_test, y_probability))

# 9. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Genuine", "Fraud"],
    yticklabels=["Genuine", "Fraud"]
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.tight_layout()
plt.savefig("outputs/06_random_forest_confusion_matrix.png")
plt.show()

# 10. Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\n========== TOP 10 IMPORTANT FEATURES ==========")
print(importance.head(10))

plt.figure(figsize=(10, 6))

importance.head(10).sort_values().plot(kind="barh")

plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig("outputs/07_feature_importance.png")
plt.show()

print("\nSTEP 5 COMPLETED SUCCESSFULLY!")
