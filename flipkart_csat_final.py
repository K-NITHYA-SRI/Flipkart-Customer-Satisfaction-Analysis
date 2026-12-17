
# ================================================================
# FLIPKART CUSTOMER SATISFACTION PREDICTION
# FINAL TRAINING AND EVALUATION
# ================================================================

import warnings
warnings.filterwarnings("ignore")

import json
import time
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ================================================================
# 1. PROJECT CONFIGURATION
# ================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Customer_support_data.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "CSAT Score"
RANDOM_STATE = 42

BEST_PARAMS = {
    "n_estimators": 150,
    "min_samples_split": 10,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "max_depth": None
}

start_time = time.time()

print("=" * 75)
print("FLIPKART CUSTOMER SATISFACTION PREDICTION")
print("FINAL TRAINING AND TEST EVALUATION")
print("=" * 75)
print("Hyperparameter tuning will NOT be repeated.")

# ================================================================
# 2. LOAD AND CLEAN DATA
# ================================================================

print("\n[1/10] LOADING DATASET")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Check that Customer_support_data.csv is inside the data folder."
    )

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Original shape:", df.shape)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

print("\n[2/10] DATA CLEANING")

print("Duplicate rows:", df.duplicated().sum())

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df[df[TARGET].isin([1, 2, 3, 4, 5])].copy()
df[TARGET] = df[TARGET].astype(int)

if df.empty or df[TARGET].nunique() < 2:
    raise ValueError("Not enough valid CSAT classes.")

print("Shape after cleaning:", df.shape)
print("\nCSAT distribution:")
print(df[TARGET].value_counts().sort_index())

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x=TARGET, order=[1, 2, 3, 4, 5])
plt.title("Distribution of Customer Satisfaction Scores")
plt.xlabel("CSAT Score")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "00_csat_distribution.png", dpi=300)
plt.close()

# ================================================================
# 3. FEATURE ENGINEERING
# ================================================================

print("\n[3/10] FEATURE ENGINEERING")

def find_column(candidates, columns):
    lookup = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None

reported_candidates = [
    "issue_reported_at",
    "issue_reported",
    "issue_reported at",
    "reported_at",
    "created_at"
]

responded_candidates = [
    "issue_responded_at",
    "issue_responded",
    "issue_responded at",
    "responded_at",
    "response_at"
]

reported_col = find_column(reported_candidates, df.columns)
responded_col = find_column(responded_candidates, df.columns)

engineered_time_columns = []

if reported_col and responded_col:
    reported = pd.to_datetime(df[reported_col], errors="coerce")
    responded = pd.to_datetime(df[responded_col], errors="coerce")

    duration = (responded - reported).dt.total_seconds() / 60
    duration = duration.where((duration >= 0) & (duration <= 43200))

    df["Issue_Resolution_Time_Minutes"] = duration
    df["Reported_Hour"] = reported.dt.hour
    df["Reported_Day"] = reported.dt.dayofweek
    df["Reported_Month"] = reported.dt.month

    engineered_time_columns = [
        "Issue_Resolution_Time_Minutes",
        "Reported_Hour",
        "Reported_Day",
        "Reported_Month"
    ]

    print("Created time-based features.")
else:
    print("Timestamp pair not found. Continuing without time features.")

# ================================================================
# 4. FEATURE SELECTION
# ================================================================

print("\n[4/10] FEATURE SELECTION")

X = df.drop(columns=[TARGET]).copy()
y = df[TARGET].copy()

identifier_names = {
    "id", "customer_id", "order_id", "ticket_id", "case_id",
    "conversation_id", "interaction_id", "agent_id", "unique_id",
    "customerid", "orderid", "ticketid"
}

leakage_keywords = [
    "csat", "rating", "feedback", "survey_response",
    "customer_review", "review_text", "satisfaction_score"
]

text_keywords = [
    "remark", "comment", "description", "response_text", "feedback_text"
]

timestamp_keywords = [
    "timestamp", "reported_at", "responded_at",
    "created_at", "updated_at"
]

columns_to_drop = []

for col in X.columns:
    normalized = str(col).strip().lower()
    normalized = re.sub(r"[\s\-]+", "_", normalized)

    if normalized in identifier_names:
        columns_to_drop.append(col)
        continue

    if any(keyword in normalized for keyword in leakage_keywords):
        columns_to_drop.append(col)
        continue

    if any(keyword in normalized for keyword in text_keywords):
        columns_to_drop.append(col)
        continue

    if any(keyword in normalized for keyword in timestamp_keywords):
        if col not in engineered_time_columns:
            columns_to_drop.append(col)

X.drop(columns=list(dict.fromkeys(columns_to_drop)),
       inplace=True, errors="ignore")

print("Excluded columns:", columns_to_drop if columns_to_drop else "None")

all_missing = X.columns[X.isna().all()].tolist()
if all_missing:
    X.drop(columns=all_missing, inplace=True)

high_missing = [
    col for col in X.columns
    if X[col].isna().mean() > 0.90
]
if high_missing:
    X.drop(columns=high_missing, inplace=True)

constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=False) <= 1
]
if constant_columns:
    X.drop(columns=constant_columns, inplace=True)

if X.shape[1] == 0:
    raise ValueError("No usable features remain.")

for col in X.columns:
    if pd.api.types.is_datetime64_any_dtype(X[col]):
        X[col] = X[col].astype("int64").astype("float64")
        X[col] = X[col].replace(float(np.iinfo(np.int64).min), np.nan)

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = [
    col for col in X.columns if col not in numeric_features
]

print("\nSelected features:")
print(X.columns.tolist())
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# ================================================================
# 5. TRAIN / VALIDATION / TEST SPLIT
# ================================================================

print("\n[5/10] SPLITTING DATA")

class_counts = y.value_counts()
if class_counts.min() < 5:
    raise ValueError("A CSAT class has fewer than five records.")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

X_final_train = pd.concat([X_train, X_val], axis=0)
y_final_train = pd.concat([y_train, y_val], axis=0)

print("Final training records:", len(X_final_train))

# ================================================================
# 6. PREPROCESSING
# ================================================================

print("\n[6/10] CREATING PREPROCESSING PIPELINE")

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler())
])

try:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=20,
        max_categories=50
    )
except TypeError:
    encoder = OneHotEncoder(handle_unknown="ignore")

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", encoder)
])

transformers = []

if numeric_features:
    transformers.append(("numeric", numeric_pipeline, numeric_features))

if categorical_features:
    transformers.append(("categorical", categorical_pipeline, categorical_features))

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)

# ================================================================
# 7. FINAL RANDOM FOREST TRAINING
# ================================================================

print("\n[7/10] FINAL MODEL TRAINING")
print("Selected model: Random Forest Tuned")
print("Parameters:", BEST_PARAMS)

final_classifier = RandomForestClassifier(
    **BEST_PARAMS,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=RANDOM_STATE
)

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", final_classifier)
])

print("Training started. Please keep this terminal open.")
final_model.fit(X_final_train, y_final_train)
print("Final model training completed successfully.")

# ================================================================
# 8. FINAL TEST EVALUATION
# ================================================================

print("\n[8/10] FINAL TEST EVALUATION")

y_pred = final_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
balanced_acc = balanced_accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall_macro = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
f1_macro = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)
recall_weighted = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)
f1_weighted = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print("\nSELECTED MODEL: Random Forest Tuned")
print("\nTEST METRICS")
print("-" * 60)
print("Accuracy:", round(accuracy, 4))
print("Balanced Accuracy:", round(balanced_acc, 4))
print("Macro Precision:", round(precision_macro, 4))
print("Macro Recall:", round(recall_macro, 4))
print("Macro F1:", round(f1_macro, 4))
print("Weighted Precision:", round(precision_weighted, 4))
print("Weighted Recall:", round(recall_weighted, 4))
print("Weighted F1:", round(f1_weighted, 4))

report_text = classification_report(y_test, y_pred, zero_division=0)
print("\nCLASSIFICATION REPORT")
print(report_text)

actual_low = y_test.isin([1, 2]).astype(int)
predicted_low = pd.Series(y_pred, index=y_test.index).isin([1, 2]).astype(int)

low_precision = precision_score(actual_low, predicted_low, zero_division=0)
low_recall = recall_score(actual_low, predicted_low, zero_division=0)
low_f1 = f1_score(actual_low, predicted_low, zero_division=0)

print("\nLOW-CSAT (SCORES 1 AND 2) METRICS")
print("Low-CSAT Precision:", round(low_precision, 4))
print("Low-CSAT Recall:", round(low_recall, 4))
print("Low-CSAT F1:", round(low_f1, 4))

roc_auc = None
try:
    probabilities = final_model.predict_proba(X_test)
    roc_auc = roc_auc_score(
        y_test,
        probabilities,
        labels=final_model.classes_,
        multi_class="ovr",
        average="macro"
    )
    print("Multiclass ROC-AUC:", round(roc_auc, 4))
except Exception as error:
    print("ROC-AUC unavailable:", error)

# ================================================================
# 9. SAVE REPORTS, CHARTS AND MODEL
# ================================================================

print("\n[9/10] GENERATING OUTPUT FILES")

labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)
plt.title("Final Model Confusion Matrix")
plt.xlabel("Predicted CSAT Score")
plt.ylabel("Actual CSAT Score")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_final_confusion_matrix.png", dpi=300)
plt.close()

report_dict = classification_report(
    y_test, y_pred, output_dict=True, zero_division=0
)
pd.DataFrame(report_dict).transpose().to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

predictions_df = pd.DataFrame({
    "Actual_CSAT_Score": y_test.values,
    "Predicted_CSAT_Score": y_pred
})
predictions_df["Correct"] = (
    predictions_df["Actual_CSAT_Score"]
    == predictions_df["Predicted_CSAT_Score"]
)
predictions_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

try:
    classifier = final_model.named_steps["classifier"]
    fitted_preprocessor = final_model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    }).sort_values("Importance", ascending=False)

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    top_features = importance_df.head(15)

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=top_features,
        x="Importance",
        y="Feature"
    )
    plt.title("Top 15 Important Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_feature_importance.png", dpi=300)
    plt.close()

    print("\nTop 15 important features:")
    print(top_features.to_string(index=False))

except Exception as error:
    print("Feature importance could not be generated:", error)

model_path = MODEL_DIR / "flipkart_csat_improved_model.pkl"
joblib.dump(final_model, model_path)
print("\nModel saved:", model_path)

metrics = {
    "selected_model": "Random Forest Tuned",
    "best_parameters": BEST_PARAMS,
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_acc),
    "macro_precision": float(precision_macro),
    "macro_recall": float(recall_macro),
    "macro_f1": float(f1_macro),
    "weighted_precision": float(precision_weighted),
    "weighted_recall": float(recall_weighted),
    "weighted_f1": float(f1_weighted),
    "low_csat_precision": float(low_precision),
    "low_csat_recall": float(low_recall),
    "low_csat_f1": float(low_f1),
    "multiclass_roc_auc": float(roc_auc) if roc_auc is not None else None,
    "training_records": int(len(X_final_train)),
    "testing_records": int(len(X_test)),
    "feature_count": int(X.shape[1])
}

with open(OUTPUT_DIR / "final_model_metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

# ================================================================
# 10. RELOAD MODEL AND VERIFY
# ================================================================

print("\n[10/10] VERIFYING SAVED MODEL")

loaded_model = joblib.load(model_path)
sample = X_test.head(5)
sample_predictions = loaded_model.predict(sample)

print("Actual scores:", y_test.head(5).tolist())
print("Predicted scores:", sample_predictions.tolist())
print("Model reload successful.")

elapsed_time = time.time() - start_time

print("\n" + "=" * 75)
print("FINAL TRAINING AND EVALUATION COMPLETED")
print("=" * 75)
print("Selected model: Random Forest Tuned")
print("Test Accuracy:", round(accuracy, 4))
print("Test Balanced Accuracy:", round(balanced_acc, 4))
print("Test Macro F1:", round(f1_macro, 4))
print("Low-CSAT Recall:", round(low_recall, 4))
print("Multiclass ROC-AUC:", roc_auc)
print("Execution time:", round(elapsed_time, 2), "seconds")

print("\nGENERATED OUTPUT FILES")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(path.name)

print("\nSAVED MODEL")
print(model_path)
print("=" * 75)
