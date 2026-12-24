
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE


# -----------------------------------
# 1. LOAD DATASET
# -----------------------------------

print("Loading dataset...")

data = pd.read_csv("data/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]


# -----------------------------------
# 2. SPLIT DATA
# -----------------------------------

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -----------------------------------
# 3. FEATURE SCALING
# -----------------------------------

print("Scaling features...")

scaler = StandardScaler()

X_train = X_train.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)


# -----------------------------------
# 4. HANDLE IMBALANCED DATA
# -----------------------------------

print("Applying SMOTE...")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)


# -----------------------------------
# 5. TRAIN RANDOM FOREST
# -----------------------------------

print("Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train_smote, y_train_smote)


# -----------------------------------
# 6. SAVE MODEL FILES
# -----------------------------------

print("Saving model files...")

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(X.columns.tolist(), "models/features.pkl")


# -----------------------------------
# 7. COMPLETION MESSAGE
# -----------------------------------

print("\nModel saved successfully!")

print("Saved files:")
print("1. models/fraud_model.pkl")
print("2. models/scaler.pkl")
print("3. models/features.pkl")
