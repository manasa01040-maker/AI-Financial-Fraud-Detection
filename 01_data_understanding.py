
# ==========================================
# AI-POWERED FINANCIAL FRAUD DETECTION SYSTEM
# STEP 1: DATASET UNDERSTANDING
# ==========================================

# Import required library
import pandas as pd

# Load the dataset
data = pd.read_csv("data/creditcard.csv")

# 1. Display first five rows
print("\n FIRST FIVE ROWS")
print(data.head())

# 2. Display dataset dimensions
print("\n DATASET SHAPE")
print(data.shape)

# 3. Display column names
print("\n COLUMN NAMES")
print(data.columns)

# 4. Check dataset information
print("\n DATASET INFORMATION")
data.info()

# 5. Check missing values
print("\n MISSING VALUES")
print(data.isnull().sum())

# 6. Count genuine and fraudulent transactions
print("\n TRANSACTION CLASS DISTRIBUTION")
print(data["Class"].value_counts())

# 7. Calculate percentage of fraud transactions
print("\n TRANSACTION PERCENTAGE")
print(data["Class"].value_counts(normalize=True) * 100)

print("\n DATASET UNDERSTANDING COMPLETED!")
print("MY PROJECT IS RUNNING!")