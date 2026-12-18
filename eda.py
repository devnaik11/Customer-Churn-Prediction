import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('dataset/customer_churn.csv')

print(df.head())
print(df.info())
print(df.describe())

print(df.isnull().sum())

#1
sns.countplot(data=df, x='churn')
plt.title('1. Churn Distribution')
plt.show()

#2
sns.countplot(data=df, x='subscription_type', hue='churn')
plt.title('2. Churn Distribution by Subscription Type')
plt.show()

#3
sns.boxplot(data=df,x='churn', y='usage_hours')
plt.title('3. Usage hours vs Churn')
plt.show()

#4
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("4. Correlation Heatmap")
plt.show()