
# AI-Powered Financial Fraud Detection System

## About the Project
A machine learning-based system designed to detect fraudulent credit card transactions using historical transaction data.

## Problem Statement
Credit card fraud is a major challenge in digital payments. This project uses machine learning to identify suspicious transactions and distinguish fraudulent transactions from genuine ones.

## Objectives
- Analyze credit card transaction data.
- Perform data preprocessing.
- Handle imbalanced data using SMOTE.
- Train and compare machine learning models.
- Evaluate model performance.
- Explain predictions using SHAP.
- Develop an interactive dashboard.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- SHAP
- Streamlit
- Joblib

## Algorithms
1. Logistic Regression
2. Random Forest

## Dataset
Kaggle Credit Card Fraud Detection Dataset:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains 284,807 transactions and 31 columns.

Class 0: Genuine transaction  
Class 1: Fraudulent transaction

Download the dataset separately and place `creditcard.csv` inside the `data` folder.

## Project Features
- Data Understanding
- Exploratory Data Analysis
- Data Preprocessing
- Model Training
- Model Comparison
- SMOTE
- SHAP Explainability
- Streamlit Dashboard
- Model Saving and Testing

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the dashboard:

streamlit run 09_fraud_dashboard.py

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## Future Enhancements
- Real-time fraud detection
- Automated fraud alerts
- Banking system integration
- Advanced machine learning models

## Author
BSc Data Science Student
