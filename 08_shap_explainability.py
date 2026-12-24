
# ==========================================
# STEP 8: EXPLAINABLE AI USING SHAP
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

os.makedirs("outputs", exist_ok=True)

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

# 5. Apply SMOTE to training data
print("\nApplying SMOTE...")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("SMOTE Completed!")

# 6. Train Random Forest
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_smote, y_train_smote)

print("Model Training Completed!")

# 7. Select a small sample for SHAP
X_sample = X_test.sample(
    n=200,
    random_state=42
)

# 8. Create SHAP explainer
print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_result = explainer(
    X_sample,
    check_additivity=False
)

# 9. Extract fraud-class SHAP values
values = shap_result.values

if values.ndim == 3:
    fraud_values = values[:, :, 1]
else:
    fraud_values = values

base_values = shap_result.base_values

if np.ndim(base_values) == 2:
    fraud_base_values = base_values[:, 1]
elif np.ndim(base_values) == 1:
    fraud_base_values = base_values
else:
    fraud_base_values = np.repeat(
        base_values,
        len(X_sample)
    )

print("SHAP Values Calculated!")

# 10. Global feature importance
global_explanation = shap.Explanation(
    values=fraud_values,
    data=X_sample.values,
    feature_names=X_sample.columns.tolist()
)

plt.figure(figsize=(10, 6))

shap.plots.bar(
    global_explanation,
    max_display=10,
    show=False
)

plt.title("Top Features Affecting Fraud Predictions")
plt.tight_layout()

plt.savefig("outputs/10_shap_feature_importance.png")
plt.show()

# 11. Explain one transaction
probabilities = model.predict_proba(X_sample)[:, 1]

fraud_indices = np.where(probabilities >= 0.5)[0]

if len(fraud_indices) > 0:
    row_index = int(fraud_indices[0])
else:
    row_index = int(np.argmax(probabilities))

single_explanation = shap.Explanation(
    values=fraud_values[row_index],
    base_values=float(fraud_base_values[row_index]),
    data=X_sample.iloc[row_index].values,
    feature_names=X_sample.columns.tolist()
)

print("\n========== TRANSACTION EXPLANATION ==========")
print("Predicted Fraud Probability:", probabilities[row_index])
print("Predicted Class:", model.predict(X_sample.iloc[[row_index]])[0])

plt.figure(figsize=(10, 6))

shap.plots.waterfall(
    single_explanation,
    max_display=10,
    show=False
)

plt.title("SHAP Explanation for One Transaction")
plt.tight_layout()

plt.savefig("outputs/11_shap_waterfall.png")
plt.show()

print("\nSTEP 8 COMPLETED SUCCESSFULLY!")
