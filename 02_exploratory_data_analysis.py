
# ==========================================
# AI-POWERED FINANCIAL FRAUD DETECTION SYSTEM
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
data = pd.read_csv("data/creditcard.csv")

# Create folder to save graphs
os.makedirs("outputs", exist_ok=True)

# 1. Basic dataset information
print("\n========== DATASET INFORMATION ==========")
print("Dataset Shape:", data.shape)
print("\nColumn Names:")
print(data.columns.tolist())

# 2. Check missing values
print("\n========== MISSING VALUES ==========")
print(data.isnull().sum().sum())

# 3. Transaction distribution
print("\n========== TRANSACTION DISTRIBUTION ==========")
print(data["Class"].value_counts())

# Calculate transaction percentages
print("\n========== TRANSACTION PERCENTAGES ==========")
print(data["Class"].value_counts(normalize=True) * 100)

# 4. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(data.describe())

# 5. Compare transaction amounts
print("\n========== AMOUNT BY TRANSACTION TYPE ==========")
print(data.groupby("Class")["Amount"].describe())

# ------------------------------------------
# GRAPH 1: GENUINE VS FRAUD TRANSACTIONS
# ------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=data, x="Class")

plt.title("Genuine vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.savefig("outputs/01_transaction_distribution.png")
plt.show()

# ------------------------------------------
# GRAPH 2: TRANSACTION AMOUNT DISTRIBUTION
# ------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(data["Amount"], bins=50, kde=True)

plt.title("Distribution of Transaction Amounts")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.savefig("outputs/02_amount_distribution.png")
plt.show()

# ------------------------------------------
# GRAPH 3: FRAUD VS GENUINE AMOUNTS
# ------------------------------------------

plt.figure(figsize=(7, 5))

sns.boxplot(data=data, x="Class", y="Amount")

plt.yscale("symlog")
plt.title("Transaction Amount by Class")
plt.xlabel("Transaction Class")
plt.ylabel("Amount (Symmetric Log Scale)")

plt.savefig("outputs/03_amount_comparison.png")
plt.show()

# ------------------------------------------
# GRAPH 4: CORRELATION WITH FRAUD CLASS
# ------------------------------------------

correlations = data.corr()["Class"].drop("Class")
top_features = correlations.abs().nlargest(10).index.tolist()
top_features.append("Class")

plt.figure(figsize=(10, 7))

sns.heatmap(
    data[top_features].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation of Top Features with Fraud Class")

plt.savefig("outputs/04_correlation_heatmap.png")
plt.show()

print("\n========== EDA COMPLETED SUCCESSFULLY ==========")
print("All graphs saved inside the outputs folder.")
print("EDA FILE IS RUNNING!")