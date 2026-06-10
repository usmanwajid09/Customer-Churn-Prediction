# Task 3: Customer Churn Prediction
Optimus Automate Virtual Internship | Machine Learning Task 3

A classification model built to predict customer churn using synthetic telecom customer data, resolving class imbalance with SMOTE.

## Workflow & Features
- **Exploratory Data Analysis**: Investigates churn rates by contract types, internet services, tenure length, and monthly charges.
- **Imbalance Handling**: Employs **SMOTE** (Synthetic Minority Over-sampling Technique) to balance churn and non-churn classes in training data.
- **Algorithms Evaluated**:
  - **Logistic Regression**
  - **Random Forest Classifier**
  - **Gradient Boosting Classifier**
- **Metrics Computed**: Accuracy, Precision, Recall, F1-Score, and AUC-ROC.

## Tech Stack
- **Python 3.x**
- **Libraries**: `scikit-learn`, `imbalanced-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`

## Generated Plots
- `task3_eda.png`: Analysis of tenure distributions, monthly charges, and contract features.
- `task3_results.png`: ROC Curves for all classifiers, the confusion matrix for the best model, and Random Forest feature importances.

## How to Run
```bash
python task3_churn.py
```
