import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier


print("Loading dataset...")
df = pd.read_csv("data/ctr_dataset.csv")

# Separate features and target
X = df.drop("click", axis=1)
y = df["click"]

# Define column types
categorical_cols = ["device_type", "ad_category", "time_of_day"]
numerical_cols = ["age", "previous_clicks"]

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols),
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models to compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100),
    "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=3),
    "XGBoost": XGBClassifier(eval_metric="logloss", n_estimators=200)
}

results = []

print("\nTraining and evaluating models...\n")

for name, classifier in models.items():
    print(f"Training {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append([name, accuracy, auc])

    print(f"{name} completed ✅\n")

# Create comparison table
results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "ROC-AUC"])
results_df = results_df.sort_values(by="ROC-AUC", ascending=False)

print("\n===== FINAL MODEL COMPARISON =====\n")
print(results_df)

# Select best model
best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest Model: {best_model_name}")

best_classifier = models[best_model_name]

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", best_classifier)
    ]
)

final_pipeline.fit(X_train, y_train)

# Save best model
joblib.dump(final_pipeline, "model.pkl")

print("\nBest model saved as model.pkl")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix
import seaborn as sns



plt.figure(figsize=(8,6))

for name, classifier in models.items():
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.plot(fpr, tpr, label=name)

plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Comparison")
plt.legend()
plt.show()


plt.figure(figsize=(10,5))
plt.bar(results_df["Model"], results_df["ROC-AUC"])
plt.xticks(rotation=45)
plt.ylabel("ROC-AUC Score")
plt.title("Model Comparison (ROC-AUC)")
plt.show()


best_pipeline = final_pipeline
y_pred_best = best_pipeline.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Best Model")
plt.show()

best_model = best_pipeline.named_steps["classifier"]

if hasattr(best_model, "feature_importances_"):
    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = best_model.feature_importances_

    feat_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(8,6))
    plt.barh(feat_imp["Feature"][:10], feat_imp["Importance"][:10])
    plt.gca().invert_yaxis()
    plt.title("Top 10 Feature Importances")
    plt.show()