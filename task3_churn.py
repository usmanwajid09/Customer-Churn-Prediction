"""
=============================================================
TASK 3: Customer Churn Prediction
OptimusAutomate Virtual Internship – Machine Learning
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_auc_score, roc_curve)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  TASK 3 – CUSTOMER CHURN PREDICTION")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC CHURN DATASET
#    (mirrors real Telco Churn structure)
# ─────────────────────────────────────────────
np.random.seed(42)
n = 5000

tenure         = np.random.randint(1, 73, n)
monthly_charge = np.random.uniform(20, 120, n)
total_charges  = tenure * monthly_charge + np.random.normal(0, 50, n)
contract       = np.random.choice(['Month-to-month','One year','Two year'],
                                   n, p=[0.55, 0.25, 0.20])
internet       = np.random.choice(['DSL','Fiber optic','No'], n, p=[0.35, 0.45, 0.20])
payment        = np.random.choice(['Electronic check','Mailed check',
                                   'Bank transfer','Credit card'], n)
senior         = np.random.binomial(1, 0.16, n)
dependents     = np.random.binomial(1, 0.30, n)
tech_support   = np.random.choice(['Yes','No','No internet service'], n, p=[0.28,0.50,0.22])

# Churn probability influenced by contract & tenure
churn_prob = (0.40 * (contract == 'Month-to-month') +
              0.10 * (contract == 'One year') +
              0.03 * (contract == 'Two year') -
              0.003 * tenure +
              0.002 * monthly_charge +
              0.05  * senior)
churn_prob = np.clip(churn_prob, 0.03, 0.85)
churn = np.random.binomial(1, churn_prob, n)

df = pd.DataFrame({
    'tenure': tenure, 'monthly_charges': monthly_charge,
    'total_charges': total_charges, 'contract': contract,
    'internet_service': internet, 'payment_method': payment,
    'senior_citizen': senior, 'dependents': dependents,
    'tech_support': tech_support, 'churn': churn
})

print(f"\n[INFO] Dataset shape: {df.shape}")
print(f"[INFO] Churn rate: {df['churn'].mean()*100:.1f}%")

# ─────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.suptitle("Task 3 – Customer Churn EDA", fontsize=18, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# Class balance
ax1 = fig.add_subplot(gs[0, 0])
df['churn'].value_counts().plot(kind='bar', color=['#2ecc71','#e74c3c'], ax=ax1, edgecolor='white')
ax1.set_title("Churn Class Balance")
ax1.set_xticklabels(['No Churn','Churn'], rotation=0)
ax1.set_ylabel("Count")

# Contract type vs churn
ax2 = fig.add_subplot(gs[0, 1])
df.groupby('contract')['churn'].mean().sort_values().plot(
    kind='bar', color=['#3498db','#9b59b6','#e74c3c'], ax=ax2, edgecolor='white')
ax2.set_title("Churn Rate by Contract")
ax2.set_ylabel("Churn Rate")
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=15)

# Tenure vs churn
ax3 = fig.add_subplot(gs[0, 2])
df[df['churn']==1]['tenure'].plot(kind='hist', alpha=0.6, color='#e74c3c', bins=20, ax=ax3, label='Churn')
df[df['churn']==0]['tenure'].plot(kind='hist', alpha=0.6, color='#2ecc71', bins=20, ax=ax3, label='No Churn')
ax3.set_title("Tenure Distribution by Churn")
ax3.set_xlabel("Tenure (months)"); ax3.legend()

# Monthly charges vs churn
ax4 = fig.add_subplot(gs[1, 0])
df.boxplot(column='monthly_charges', by='churn', ax=ax4, grid=False,
           boxprops=dict(color='#2980b9'), medianprops=dict(color='red'))
ax4.set_title("Monthly Charges by Churn")
plt.sca(ax4); plt.title("Monthly Charges by Churn")
ax4.set_xticklabels(['No Churn','Churn'])

# Internet service vs churn
ax5 = fig.add_subplot(gs[1, 1])
df.groupby('internet_service')['churn'].mean().plot(
    kind='bar', color=['#f39c12','#1abc9c','#e74c3c'], ax=ax5, edgecolor='white')
ax5.set_title("Churn Rate by Internet Service")
ax5.set_ylabel("Churn Rate")
ax5.set_xticklabels(ax5.get_xticklabels(), rotation=15)

# Heatmap
ax6 = fig.add_subplot(gs[1, 2])
num_cols = ['tenure','monthly_charges','total_charges','senior_citizen','dependents','churn']
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax6, linewidths=0.5)
ax6.set_title("Correlation Heatmap")

plt.savefig("task3_eda.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] EDA plot saved → task3_eda.png")

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
data = df.copy()
le = LabelEncoder()
for col in ['contract','internet_service','payment_method','tech_support']:
    data[col] = le.fit_transform(data[col])

X = data.drop('churn', axis=1)
y = data['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE – handle class imbalance
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"\n[INFO] After SMOTE – Train size: {X_train_sm.shape[0]}, "
      f"Balance: {y_train_sm.mean()*100:.1f}% churn")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Logistic Regression" : LogisticRegression(max_iter=500, random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=200, random_state=42),
}

results = {}
for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_sc, y_train_sm)
        preds = model.predict(X_test_sc)
        proba = model.predict_proba(X_test_sc)[:, 1]
    else:
        model.fit(X_train_sm, y_train_sm)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "model": model, "preds": preds, "proba": proba,
        "accuracy" : accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall"   : recall_score(y_test, preds),
        "f1"       : f1_score(y_test, preds),
        "auc"      : roc_auc_score(y_test, proba),
    }
    m = results[name]
    print(f"\n  ── {name} ──")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1-Score : {m['f1']:.4f}")
    print(f"  AUC-ROC  : {m['auc']:.4f}")

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE (best model = RF)
# ─────────────────────────────────────────────
rf_model = results["Random Forest"]["model"]
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

# ─────────────────────────────────────────────
# 6. RESULT PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Task 3 – Model Evaluation", fontsize=16, fontweight='bold')

# ROC curves
ax = axes[0]
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['proba'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
ax.plot([0,1],[0,1],'k--')
ax.set_title("ROC Curves"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.legend(fontsize=8)

# Confusion matrix – best model
best = max(results, key=lambda k: results[k]['f1'])
cm = confusion_matrix(y_test, results[best]['preds'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['No Churn','Churn'], yticklabels=['No Churn','Churn'])
axes[1].set_title(f"Confusion Matrix\n{best}")
axes[1].set_ylabel("Actual"); axes[1].set_xlabel("Predicted")

# Feature importance
feat_imp.head(8).sort_values().plot(kind='barh', ax=axes[2],
                                     color='#e67e22', edgecolor='white')
axes[2].set_title("Random Forest – Feature Importance")
axes[2].set_xlabel("Importance")

plt.tight_layout()
plt.savefig("task3_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] Results plot saved → task3_results.png")
print("\n[DONE] Task 3 complete.\n")
