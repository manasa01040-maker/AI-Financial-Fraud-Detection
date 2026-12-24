
# ==========================================
# STEP 7: SMOTE FOR FRAUD DETECTION
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

os.makedirs("outputs", exist_ok=True)

print("Dataset Loaded Successfully!")

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split dataset BEFORE applying SMOTE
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

# 5. Check class distribution before SMOTE
print("\nBefore SMOTE:")
print(y_train.value_counts())

# 6. Apply SMOTE ONLY to training data
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

# 7. Train Random Forest
print("\nTraining Random Forest with SMOTE...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_smote, y_train_smote)

print("Model Training Completed!")

# 8. Predict on original test data
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 9. Evaluate model
print("\n========== SMOTE CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_probability))

print("\nPR-AUC Score:")
print(average_precision_score(y_test, y_probability))

# 10. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

plt.imshow(cm, cmap="Blues")
plt.colorbar()

plt.xticks([0, 1], ["Genuine", "Fraud"])
plt.yticks([0, 1], ["Genuine", "Fraud"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest with SMOTE - Confusion Matrix")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("outputs/09_smote_confusion_matrix.png")
plt.show()

print("\nSTEP 7 COMPLETED SUCCESSFULLY!")
