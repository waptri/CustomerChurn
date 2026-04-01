import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("customer_churn_dataset-training-master.csv")

# STEP 1 DATA LOADING AND INSPECTION 
# What you’re looking for:
#Data types (categorical vs numeric)
#Missing values
#Target variable (churn)
print(df.head())
print(df.info())
print(df.describe())
print(df.columns)

# STEP 2 DATA CLEANING
#Check for blanks spaces
print(df.isnull().sum())

# Checking for duplicates
print(df.duplicated())

# Droping duplicates if there is any
print(df.drop_duplicates())

# STEP 3 EXPLORATORY DATA ANALYSIS
print(df['Churn'].value_counts(normalize=True))

# Analyzing which gender churns the most
print(df.groupby('Gender')['Churn'].value_counts())

#Analyzing which age churns the most ?
print(df.groupby('Age')['Churn'].mean())

# sort ages by highest churn
print(df.groupby('Age')['Churn'].mean().sort_values(ascending=False))

# Finding which gender has many payment delay
print(df.groupby('Gender')['Payment Delay'].mean())

# Analyzing which gender and age are less active
print(df.groupby(['Gender', 'Age'])[['Usage Frequency', 'Last Interaction']].mean().sort_values(by='Usage Frequency', ascending=False))

# STEP 4 DATA VISUALIZATION 
# Basic churn distribution (counts)
print(df['Churn'].value_counts().plot(kind='bar'))
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.show()

# Basic churn distribution (counts)
ax = df['Churn'].value_counts().plot(kind='bar', color=['skyblue', 'Orange'])
plt.title("Churn Distribution")
plt.xlabel('Churn')
plt.ylabel('Count')
# Add numbers on top of bars
for i in ax.patches:
    ax.text(i.get_x() + i.get_width()/2, i.get_height(), int(i.get_height()), 
            ha='center', va='bottom')
plt.show()

# Visualize Churn by gender
ax = df['Gender'].value_counts().plot(kind='bar', color=['navy', 'purple'])
plt.title('Churn_rate by Gender')
plt.xlabel('Gender')
plt.ylabel('Churn')
plt.show()

print(df.columns.tolist())

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

y = df['Churn']
x = df.drop(columns=['Churn'])


# Encode other categorical columns only
df = pd.get_dummies(df, drop_first=True)

# Split features and target
y = df['Churn']
x = df.drop(columns=['Churn'])

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

x = x.drop(columns=['CustomerID'])

# Initialize and train
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(x_train, y_train)

# Predict
y_pred_lr = lr_model.predict(x_test)

# Evaluate
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))


