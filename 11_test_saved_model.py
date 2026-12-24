
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

print("Loading dataset...")

data = pd.read_csv("data/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

print("Loading saved model...")

model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")

print("Saved model loaded successfully!")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Prepare test data
X_test = X_test.copy()

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Predict transactions
predictions = model.predict(X_test[features])

probabilities = model.predict_proba(X_test[features])[:, 1]

print("\nFirst 10 Predictions:")

for i in range(10):
    if predictions[i] == 1:
        result = "FRAUD"
    else:
        result = "GENUINE"

    print(
        "Transaction", i + 1,
        ":", result,
        "| Fraud Probability:",
        round(probabilities[i] * 100, 2), "%"
    )

print("\nSaved model testing completed successfully!")
