import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, recall_score
from imblearn.over_sampling import SMOTE

print("=== Step 1: Data Preprocessing & Cleaning ===")
# Load dataset
df = pd.read_csv("diabetes.csv")

# Replace invalid physiological 0 entries with NaN
invalid_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[invalid_zero_cols] = df[invalid_zero_cols].replace(0, np.nan)

X = df.drop(columns=['Outcome'])
y = df['Outcome']

# Split data into training and validation sets before transformation to prevent leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Fit advanced clinical imputer
imputer = KNNImputer(n_neighbors=5)
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# Scale clinical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Address class imbalance via SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"Balanced Dataset Counts: {np.bincount(y_train_resampled)}")

print("\n=== Step 2: Dual Algorithm Benchmarking ===")
# Algorithm 1: Logistic Regression
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_resampled, y_train_resampled)
lr_preds = lr_model.predict(X_test_scaled)
lr_recall = recall_score(y_test, lr_preds)
lr_auc = roc_auc_score(y_test, lr_model.predict_proba(X_test_scaled)[:, 1])

print("\n--- Logistic Regression Metrics ---")
print(classification_report(y_test, lr_preds))

# Algorithm 2: Random Forest Classifier
rf_model = RandomForestClassifier(max_depth=30, min_samples_split=5, random_state=42)
rf_model.fit(X_train_resampled, y_train_resampled)
rf_preds = rf_model.predict(X_test_scaled)
rf_recall = recall_score(y_test, rf_preds)
rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test_scaled)[:, 1])

print("\n--- Random Forest Metrics ---")
print(classification_report(y_test, rf_preds))

print("\n=== Step 3: Exporting Report Visualizations ===")
# Build performance comparison dataframe for thesis inclusion
metrics_df = pd.DataFrame({
    'Algorithm': ['Logistic Regression', 'Random Forest', 'Logistic Regression', 'Random Forest'],
    'Evaluation Metrics': ['Medical Recall', 'Medical Recall', 'ROC-AUC Score', 'ROC-AUC Score'],
    'Performance Score': [lr_recall, rf_recall, lr_auc, rf_auc]
})

plt.figure(figsize=(9, 5))
sns.barplot(x='Evaluation Metrics', y='Performance Score', hue='Algorithm', data=metrics_df, palette='Set1')
plt.title('Algorithm Benchmark Metrics Matrix', fontsize=12, fontweight='bold')
plt.ylim(0, 1.1)

# Annotate values onto columns
for p in plt.gca().patches:
    height = p.get_height()
    if height > 0:
        plt.gca().annotate(f"{height:.2%}", (p.get_x() + p.get_width() / 2., height + 0.02),
                    ha='center', va='center', xytext=(0, 4), textcoords='offset points', fontsize=9)

plt.tight_layout()
plt.savefig('model_comparison_matrix.png', dpi=300)
print("Saved performance benchmark to disk as 'model_comparison_matrix.png'.")

print("\n=== Step 4: System Serialization ===")
# Pickle pipeline assets safely
pickle.dump(imputer, open('imputer.pkl', 'wb'))
pickle.dump(scaler, open('scaling.pkl', 'wb'))
pickle.dump(rf_model, open('model.pkl', 'wb'))
pickle.dump(lr_model, open('logistic.pkl', 'wb'))
print("Successfully generated system files: imputer.pkl, scaling.pkl, model.pkl, logistic.pkl")