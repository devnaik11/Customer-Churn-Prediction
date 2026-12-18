import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)

df = pd.read_csv("dataset/customer_churn.csv")

X = df.drop("churn",axis=1)
y = df["churn"]

numeric_features = [
    'age', 'usage_hours', 'login_frequency'
]

categorial_features = [
    "subscription_type", "payment_history"
]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorial_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,max_depth=8,random_state=42
    )
}

result = []
best_model = None
best_score = -1

for name,model in models.items():
    pipeline = Pipeline([
        ("preprocessor",preprocessor),
        ("classifier",model)
    ])

    pipeline.fit(X_train,y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test,predictions)
    precision = precision_score(y_test,predictions,zero_division=0)
    recall = recall_score(y_test,predictions,zero_division=0)
    f1 = f1_score(y_test,predictions,zero_division=0)
    roc_auc = roc_auc_score(y_test,probabilities)

    result.append({
        "Model" : name,
        "Accuracy" : accuracy,
        "Precision" : precision,
        "Recall" : recall,
        "F1 score" : f1,
        "Roc_auc" : roc_auc
    })

    print("\n",name)
    print("Accuracy : ",accuracy)
    print("Precision : ",precision)
    print("Recall : ", recall)
    print("F1 score: ", f1)
    print("ROC AUC: ",roc_auc)

    if f1 > best_score:
        best_score = f1
        best_model = pipeline

joblib.dump(best_model,"models/churn_model.pkl")

ConfusionMatrixDisplay.from_estimator(
    best_model,X_test,y_test
)

plt.title("Best Model Confusion Matrix")
plt.savefig("models/confusion_matrix.png")
plt.show()

results_df = pd.DataFrame(result)
print("\nModel Comparision : ")
print(results_df)

results_df.set_index("Model").plot(
    kind="bar", figsize=(10,6)
)

plt.title("ML model comparison")
plt.ylabel("Score")
plt.xticks(rotation = 15)
plt.tight_layout()
plt.savefig("models/model_comparison.png")
plt.show()

results_df.to_csv("models/model_comparison.csv", index = False)
