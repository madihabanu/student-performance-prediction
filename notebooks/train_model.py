from pathlib import Path
import pandas as pd

# Find the project root (the folder above notebooks/)
ROOT = Path(__file__).resolve().parent.parent

# Load the model data
df = pd.read_csv(ROOT / "Dataset" / "model_data.csv")

# Columns we do NOT give to the model
drop_cols = ["student_id", "batch", "at_risk"]

# Split by batch: train on older batches, test on newer ones
train = df[df["batch"].isin([2022, 2023])]
test = df[df["batch"].isin([2024, 2025])]

# X = inputs, y = the answer we want to predict
X_train = train.drop(columns=drop_cols)
y_train = train["at_risk"]
X_test = test.drop(columns=drop_cols)
y_test = test["at_risk"]

print("Inputs used:", list(X_train.columns))
print("Train rows:", len(train), "| fails:", y_train.sum())
print("Test rows:", len(test), "| fails:", y_test.sum())

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# A pipeline = scaling + model, run in order
model = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])

# Learn from the training batches only
model.fit(X_train, y_train)

# Predict on the unseen test batches
pred = model.predict(X_test)

print("\nConfusion matrix (rows = real, columns = predicted):")
print(confusion_matrix(y_test, pred))

print("\nReport:")
print(classification_report(y_test, pred, target_names=["Pass", "Fail"]))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

forest = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42
)
forest.fit(X_train, y_train)
forest_pred = forest.predict(X_test)

print("\n--- RANDOM FOREST ---")
print(confusion_matrix(y_test, forest_pred))
print(classification_report(y_test, forest_pred, target_names=["Pass", "Fail"]))

# AUC: how well each model ranks students by risk (0.5 = guessing, 1 = perfect)
print("AUC Logistic:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 2))
print("AUC Forest:  ", round(roc_auc_score(y_test, forest.predict_proba(X_test)[:, 1]), 2))

import joblib
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

def summarise(name, fitted):
    pred = fitted.predict(X_test)
    prob = fitted.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, pred), 2),
        "fail_precision": round(precision_score(y_test, pred), 2),
        "fail_recall": round(recall_score(y_test, pred), 2),
        "fail_f1": round(f1_score(y_test, pred), 2),
        "auc": round(roc_auc_score(y_test, prob), 2),
        "caught": tp, "missed": fn, "false_alarms": fp, "correct_passes": tn,
    }

models_dir = ROOT / "Models"
models_dir.mkdir(exist_ok=True)

# 1. Save the test results of both models
rows = [summarise("Logistic Regression", model), summarise("Random Forest", forest)]
pd.DataFrame(rows).to_csv(models_dir / "metrics.csv", index=False)

# 2. Retrain the chosen model on ALL batches, then save it
final_model = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
final_model.fit(df.drop(columns=drop_cols), df["at_risk"])
joblib.dump(final_model, models_dir / "model.pkl")

print("\nSaved metrics.csv and model.pkl in", models_dir)