
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from imblearn.over_sampling import SMOTE


# -----------------------------------
# 1. PAGE SETTINGS
# -----------------------------------

st.set_page_config(
    page_title="AI Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

st.title("AI-Powered Financial Fraud Detection System")
st.write("Machine Learning Based Credit Card Fraud Detection")

st.divider()


# -----------------------------------
# 2. LOAD DATASET
# -----------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("data/creditcard.csv")


data = load_data()

st.success("Dataset loaded successfully!")


# -----------------------------------
# 3. DATASET OVERVIEW
# -----------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", f"{len(data):,}")
col2.metric("Genuine Transactions", f"{(data['Class'] == 0).sum():,}")
col3.metric("Fraud Transactions", f"{(data['Class'] == 1).sum():,}")

st.subheader("First 10 Records")

st.dataframe(data.head(10), width="stretch")


# -----------------------------------
# 4. TRANSACTION DISTRIBUTION
# -----------------------------------

st.header("2. Transaction Distribution")

counts = data["Class"].value_counts().sort_index()

fig, ax = plt.subplots()

ax.bar(
    ["Genuine", "Fraud"],
    [counts.get(0, 0), counts.get(1, 0)]
)

ax.set_title("Genuine vs Fraud Transactions")
ax.set_ylabel("Number of Transactions")

st.pyplot(fig)
plt.close(fig)


# -----------------------------------
# 5. DATA PREPROCESSING
# -----------------------------------

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)


# -----------------------------------
# 6. HANDLE IMBALANCED DATA
# -----------------------------------

@st.cache_resource
def train_model(X_train, y_train):

    smote = SMOTE(random_state=42)

    X_resampled, y_resampled = smote.fit_resample(
        X_train,
        y_train
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_resampled, y_resampled)

    return model


with st.spinner("Training Random Forest model. Please wait..."):
    model = train_model(X_train, y_train)


st.success("Random Forest model trained successfully!")


# -----------------------------------
# 7. MODEL PREDICTION
# -----------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]


# -----------------------------------
# 8. MODEL PERFORMANCE
# -----------------------------------

st.header("3. Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Accuracy",
    f"{(predictions == y_test).mean() * 100:.2f}%"
)

col2.metric(
    "ROC-AUC",
    f"{roc_auc_score(y_test, probabilities):.4f}"
)

col3.metric(
    "PR-AUC",
    f"{average_precision_score(y_test, probabilities):.4f}"
)


# -----------------------------------
# 9. CLASSIFICATION REPORT
# -----------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

st.dataframe(
    pd.DataFrame(report).transpose(),
    width="stretch"
)


# -----------------------------------
# 10. CONFUSION MATRIX
# -----------------------------------

st.header("4. Confusion Matrix")

cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots()

image = ax.imshow(cm)

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Genuine", "Fraud"])
ax.set_yticklabels(["Genuine", "Fraud"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

fig.colorbar(image)

st.pyplot(fig)
plt.close(fig)


# -----------------------------------
# 11. TRANSACTION FRAUD CHECKER
# -----------------------------------

st.header("5. Transaction Fraud Checker")

st.write(
    "Enter a transaction row number from the dataset "
    "to check whether it is predicted as fraudulent."
)

transaction_number = st.number_input(
    "Transaction Row Number",
    min_value=1,
    max_value=len(data),
    value=1,
    step=1
)

if st.button("Check Transaction"):

    transaction = data.iloc[
        [[int(transaction_number) - 1]]
    ].drop(columns=["Class"])

    transaction = transaction.copy()

    transaction[["Time", "Amount"]] = scaler.transform(
        transaction[["Time", "Amount"]]
    )

    prediction = model.predict(transaction)[0]

    probability = model.predict_proba(transaction)[0][1]

    if prediction == 1:
        st.error("FRAUDULENT TRANSACTION DETECTED!")

    else:
        st.success("GENUINE TRANSACTION")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    st.write("Transaction Details")

    st.dataframe(transaction, width="stretch")


# -----------------------------------
# 12. FEATURE IMPORTANCE
# -----------------------------------

st.header("6. Important Fraud Detection Features")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

fig, ax = plt.subplots()

ax.barh(
    importance["Feature"],
    importance["Importance"]
)

ax.set_title("Top 10 Important Features")
ax.set_xlabel("Importance")
ax.invert_yaxis()

st.pyplot(fig)
plt.close(fig)


# -----------------------------------
# 13. FOOTER
# -----------------------------------

st.divider()

st.caption(
    "AI-Powered Financial Fraud Detection System | BSc Data Science Project"
)

st.caption(
    "This project uses the Kaggle Credit Card Fraud Detection dataset. "
    "It is a demonstration and is not connected to a live banking system."
)
