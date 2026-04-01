import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Data Loading
print("--- Loading Data ---")
df = pd.read_csv('/home/ubuntu/churn_analysis_data/customer_churn_dataset-training-master.csv')
print(f"Dataset Shape: {df.shape}")

# 2. Data Cleaning
print("\n--- Data Cleaning ---")
# Drop CustomerID as it's not a feature
if 'CustomerID' in df.columns:
    df = df.drop('CustomerID', axis=1)

# Check for missing values
print(f"Missing values:\n{df.isnull().sum()}")
df = df.dropna() # Simple drop for this portfolio piece

# 3. Exploratory Data Analysis (EDA)
print("\n--- Exploratory Data Analysis ---")
print(df.describe())

# Set style for plots
sns.set(style="whitegrid")

# Churn Distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='Churn', data=df, palette='viridis')
plt.title('Customer Churn Distribution')
plt.savefig('/home/ubuntu/churn_distribution.png')
plt.close()

# Churn by Gender
plt.figure(figsize=(8, 6))
sns.countplot(x='Gender', hue='Churn', data=df, palette='magma')
plt.title('Churn by Gender')
plt.savefig('/home/ubuntu/churn_by_gender.png')
plt.close()

# Churn by Age Group
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 30, 45, 60, 100], labels=['Young', 'Middle-Aged', 'Senior', 'Elderly'])
plt.figure(figsize=(10, 6))
sns.countplot(x='AgeGroup', hue='Churn', data=df, palette='cubehelix')
plt.title('Churn by Age Group')
plt.savefig('/home/ubuntu/churn_by_age.png')
plt.close()

# 4. Predictive Modeling
print("\n--- Predictive Modeling (Logistic Regression) ---")

# Encoding categorical variables
le = LabelEncoder()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Features and Target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature Importance
importance = np.abs(model.coef_[0])
feature_names = X.columns
feature_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importance}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='rocket')
plt.title('Feature Importance for Churn Prediction')
plt.savefig('/home/ubuntu/feature_importance.png')
plt.close()

print("\n--- Analysis Complete ---")
