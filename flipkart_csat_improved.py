
# ================================================================
# FLIPKART CUSTOMER SATISFACTION PREDICTION
# Complete Improved Machine Learning Project
# ================================================================

import warnings
import json
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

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

warnings.filterwarnings("ignore")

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

print("=" * 75)
print("FLIPKART CUSTOMER SATISFACTION PREDICTION")
print("IMPROVED MACHINE LEARNING EXPERIMENT")
print("=" * 75)

start_time = time.time()

# ================================================================
# 2. LOAD DATASET
# ================================================================

print("\n[1/15] LOADING DATASET")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"\nDataset not found: {DATA_PATH}\n"
        "Place Customer_support_data.csv inside the data folder."
    )

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset loaded successfully.")
print("Original shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found.\n"
        f"Available columns: {df.columns.tolist()}"
    )

# ================================================================
# 3. DATA CLEANING
# ================================================================

print("\n[2/15] DATA CLEANING")

print("\nDuplicate rows:", df.duplicated().sum())

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

df = df[df[TARGET].isin([1, 2, 3, 4, 5])].copy()

df[TARGET] = df[TARGET].astype(int)

if df.empty:
    raise ValueError("No valid CSAT scores between 1 and 5 were found.")

if df[TARGET].nunique() < 2:
    raise ValueError("The target contains fewer than two classes.")

print("Shape after target cleaning:", df.shape)

print("\nCSAT distribution:")
print(df[TARGET].value_counts().sort_index())

distribution = (
    df[TARGET].value_counts(normalize=True).sort_index() * 100
)

print("\nCSAT percentage distribution:")
print(distribution.round(2))

# Save target distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x=TARGET, order=[1, 2, 3, 4, 5])
plt.title("Distribution of Customer Satisfaction Scores")
plt.xlabel("CSAT Score")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "00_csat_distribution.png", dpi=300)
plt.close()

# ================================================================
# 4. FEATURE ENGINEERING
# ================================================================

print("\n[3/15] FEATURE ENGINEERING")

# Identify common timestamp columns without assuming exact names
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

    duration = duration.where(
        (duration >= 0) & (duration <= 43200)
    )

    df["Issue_Resolution_Time_Minutes"] = duration
    engineered_time_columns.append("Issue_Resolution_Time_Minutes")

    print("Created issue resolution duration feature.")

    # Extract useful calendar features from reported timestamp
    df["Reported_Hour"] = reported.dt.hour
    df["Reported_Day"] = reported.dt.dayofweek
    df["Reported_Month"] = reported.dt.month

    engineered_time_columns.extend([
        "Reported_Hour",
        "Reported_Day",
        "Reported_Month"
    ])

else:
    print("Recognized timestamp pair not found.")
    print("Continuing without timestamp-based feature engineering.")

# ================================================================
# 5. FEATURE SELECTION AND LEAKAGE PREVENTION
# ================================================================

print("\n[4/15] FEATURE SELECTION")

X = df.drop(columns=[TARGET]).copy()
y = df[TARGET].copy()

columns_to_drop = []

# Exact identifier column names
identifier_names = {
    "id",
    "customer_id",
    "order_id",
    "ticket_id",
    "case_id",
    "conversation_id",
    "interaction_id",
    "agent_id",
    "unique_id",
    "customerid",
    "orderid",
    "ticketid"
}

# Columns containing information that directly reveals satisfaction
leakage_keywords = [
    "csat",
    "rating",
    "feedback",
    "survey_response",
    "customer_review",
    "review_text",
    "satisfaction_score"
]

# Free-text fields generally unsuitable for this baseline experiment
text_keywords = [
    "remark",
    "comment",
    "description",
    "response_text",
    "feedback_text"
]

# Timestamp columns are removed after deriving numeric time features
timestamp_keywords = [
    "timestamp",
    "reported_at",
    "responded_at",
    "created_at",
    "updated_at"
]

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

# Remove duplicate column names from list
columns_to_drop = list(dict.fromkeys(columns_to_drop))

X.drop(columns=columns_to_drop, inplace=True, errors="ignore")

print("Excluded columns:")
print(columns_to_drop if columns_to_drop else "None")

# Remove entirely missing columns
all_missing = X.columns[X.isna().all()].tolist()

if all_missing:
    X.drop(columns=all_missing, inplace=True)
    print("Removed entirely missing columns:", all_missing)

# Remove columns with over 90% missing values
high_missing = [
    col for col in X.columns
    if X[col].isna().mean() > 0.90
]

if high_missing:
    X.drop(columns=high_missing, inplace=True)
    print("Removed high-missing columns:", high_missing)

# Remove constant columns
constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=False) <= 1
]

if constant_columns:
    X.drop(columns=constant_columns, inplace=True)
    print("Removed constant columns:", constant_columns)

if X.shape[1] == 0:
    raise ValueError(
        "No usable features remain. Review the original dataset columns."
    )

# Convert remaining datetime values into numeric values
for col in X.columns:
    if pd.api.types.is_datetime64_any_dtype(X[col]):
        X[col] = X[col].astype("int64").astype("float64")
        X[col] = X[col].replace(
            float(np.iinfo(np.int64).min),
            np.nan
        )

# Separate numeric and categorical columns
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

print("\nSelected features:")
print(X.columns.tolist())

print("\nNumeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# ================================================================
# 6. TRAIN, VALIDATION AND TEST SPLIT
# ================================================================

print("\n[5/15] SPLITTING DATA")

# Check whether every class has enough examples for stratification
class_counts = y.value_counts()

if class_counts.min() < 5:
    raise ValueError(
        "At least one CSAT class has fewer than five records. "
        "Stratified train/validation/test splitting is not reliable."
    )

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ================================================================
# 7. PREPROCESSING
# ================================================================

print("\n[6/15] CREATING PREPROCESSING PIPELINE")

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=True
    )),
    ("scaler", StandardScaler())
])

# Compatibility with different scikit-learn versions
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
    transformers.append(
        ("numeric", numeric_pipeline, numeric_features)
    )

if categorical_features:
    transformers.append(
        ("categorical", categorical_pipeline, categorical_features)
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)

# ================================================================
# 8. DEFINE CLASSIFICATION MODELS
# ================================================================

print("\n[7/15] DEFINING MACHINE LEARNING MODELS")

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1500,
        solver="lbfgs",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
}

# ================================================================
# 9. TRAIN AND COMPARE MODELS
# ================================================================

print("\n[8/15] TRAINING AND COMPARING MODELS")

validation_results = []
trained_models = {}

for model_name, classifier in models.items():

    print("\nTraining:", model_name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    result = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Balanced Accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "Macro Precision": precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro Recall": recall_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro F1": f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )
    }

    validation_results.append(result)
    trained_models[model_name] = pipeline

    print("Accuracy:", round(result["Accuracy"], 4))
    print("Balanced Accuracy:", round(result["Balanced Accuracy"], 4))
    print("Macro F1:", round(result["Macro F1"], 4))

comparison_df = pd.DataFrame(validation_results)

comparison_df.sort_values(
    "Macro F1",
    ascending=False,
    inplace=True
)

comparison_df.to_csv(
    OUTPUT_DIR / "model_comparison_validation.csv",
    index=False
)

print("\nVALIDATION COMPARISON")
print(comparison_df.to_string(index=False))

# Model comparison chart
plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison_df,
    x="Model",
    y="Macro F1"
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Validation Macro F1")
plt.xlabel("Model")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_model_comparison.png",
    dpi=300
)

plt.close()

# ================================================================
# 10. HYPERPARAMETER TUNING
# ================================================================

print("\n[9/15] HYPERPARAMETER TUNING")

best_baseline_name = comparison_df.iloc[0]["Model"]
best_baseline = trained_models[best_baseline_name]

print("Best baseline model:", best_baseline_name)

if best_baseline_name in ["Random Forest", "Extra Trees"]:

    parameter_grid = {
        "classifier__n_estimators": [150, 250, 350],
        "classifier__max_depth": [15, 20, 30, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", 0.5]
    }

else:

    parameter_grid = {
        "classifier__C": [0.01, 0.1, 1, 5, 10],
        "classifier__max_iter": [1000, 1500, 2000]
    }

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

search = RandomizedSearchCV(
    estimator=best_baseline,
    param_distributions=parameter_grid,
    n_iter=5,
    scoring="f1_macro",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=1,
    refit=True
)

search.fit(X_train, y_train)

tuned_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)

print("Best cross-validation Macro F1:", round(search.best_score_, 4))

# Compare tuned and baseline validation scores
baseline_val_pred = best_baseline.predict(X_val)
tuned_val_pred = tuned_model.predict(X_val)

baseline_val_f1 = f1_score(
    y_val, baseline_val_pred,
    average="macro",
    zero_division=0
)

tuned_val_f1 = f1_score(
    y_val, tuned_val_pred,
    average="macro",
    zero_division=0
)

if tuned_val_f1 >= baseline_val_f1:
    selected_model = tuned_model
    selected_model_name = best_baseline_name + " Tuned"
else:
    selected_model = best_baseline
    selected_model_name = best_baseline_name + " Baseline"

print("\nSelected model:", selected_model_name)
print("Baseline validation Macro F1:", round(baseline_val_f1, 4))
print("Tuned validation Macro F1:", round(tuned_val_f1, 4))

# ================================================================
# 11. REFIT SELECTED MODEL
# ================================================================

print("\n[10/15] FINAL MODEL TRAINING")

X_final_train = pd.concat([X_train, X_val])
y_final_train = pd.concat([y_train, y_val])

selected_model.fit(X_final_train, y_final_train)

# ================================================================
# 12. FINAL TEST EVALUATION
# ================================================================

print("\n[11/15] FINAL TEST EVALUATION")

y_pred = selected_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
balanced_acc = balanced_accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

recall_macro = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

precision_weighted = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall_weighted = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

print("\nSELECTED MODEL:", selected_model_name)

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

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ================================================================
# 13. LOW CSAT EVALUATION
# ================================================================

print("\n[12/15] LOW CSAT ANALYSIS")

# Scores 1 and 2 are treated as dissatisfied customers
actual_low = y_test.isin([1, 2]).astype(int)

predicted_low = pd.Series(
    y_pred,
    index=y_test.index
).isin([1, 2]).astype(int)

low_precision = precision_score(
    actual_low,
    predicted_low,
    zero_division=0
)

low_recall = recall_score(
    actual_low,
    predicted_low,
    zero_division=0
)

low_f1 = f1_score(
    actual_low,
    predicted_low,
    zero_division=0
)

print("Low-CSAT Precision:", round(low_precision, 4))
print("Low-CSAT Recall:", round(low_recall, 4))
print("Low-CSAT F1:", round(low_f1, 4))

# ================================================================
# 14. ROC-AUC
# ================================================================

print("\n[13/15] MULTICLASS ROC-AUC")

roc_auc = None

try:
    probabilities = selected_model.predict_proba(X_test)

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
        labels=selected_model.classes_,
        multi_class="ovr",
        average="macro"
    )

    print("Multiclass ROC-AUC:", round(roc_auc, 4))

except Exception as error:
    print("ROC-AUC unavailable:", error)

# ================================================================
# 15. CONFUSION MATRIX AND REPORTS
# ================================================================

print("\n[14/15] GENERATING REPORTS")

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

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

plt.savefig(
    OUTPUT_DIR / "03_final_confusion_matrix.png",
    dpi=300
)

plt.close()

# Classification report
report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

# Test predictions
predictions_df = pd.DataFrame({
    "Actual_CSAT_Score": y_test.values,
    "Predicted_CSAT_Score": y_pred
})

predictions_df["Correct"] = (
    predictions_df["Actual_CSAT_Score"]
    == predictions_df["Predicted_CSAT_Score"]
)

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# ================================================================
# 16. FEATURE IMPORTANCE
# ================================================================

print("\nGENERATING FEATURE IMPORTANCE")

try:
    classifier = selected_model.named_steps["classifier"]
    fitted_preprocessor = selected_model.named_steps["preprocessor"]

    if hasattr(classifier, "feature_importances_"):

        feature_names = fitted_preprocessor.get_feature_names_out()

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": classifier.feature_importances_
        })

        importance_df.sort_values(
            "Importance",
            ascending=False,
            inplace=True
        )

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

        plt.savefig(
            OUTPUT_DIR / "04_feature_importance.png",
            dpi=300
        )

        plt.close()

        print(top_features.to_string(index=False))

    else:
        print("Selected model does not support tree feature importance.")

except Exception as error:
    print("Feature importance could not be generated:", error)

# ================================================================
# 17. SAVE MODEL
# ================================================================

print("\nSAVING FINAL MODEL")

model_path = MODEL_DIR / "flipkart_csat_improved_model.pkl"

joblib.dump(selected_model, model_path)

print("Model saved:", model_path)

# ================================================================
# 18. SAVE METRICS
# ================================================================

metrics = {
    "selected_model": selected_model_name,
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
    "multiclass_roc_auc": (
        float(roc_auc) if roc_auc is not None else None
    ),
    "training_records": int(len(X_final_train)),
    "testing_records": int(len(X_test)),
    "feature_count": int(X.shape[1])
}

with open(
    OUTPUT_DIR / "final_model_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

# ================================================================
# 19. RELOAD AND VERIFY MODEL
# ================================================================

print("\n[15/15] VERIFYING SAVED MODEL")

loaded_model = joblib.load(model_path)

sample = X_test.head(5)

sample_predictions = loaded_model.predict(sample)

print("Actual scores:", y_test.head(5).tolist())
print("Predicted scores:", sample_predictions.tolist())

print("\nModel reload successful.")

# ================================================================
# 20. FINAL SUMMARY
# ================================================================

elapsed_time = time.time() - start_time

print("\n" + "=" * 75)
print("PROJECT EXECUTION COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nFINAL RESULTS")
print("-" * 75)

print("Selected model:", selected_model_name)
print("Test Accuracy:", round(accuracy, 4))
print("Test Balanced Accuracy:", round(balanced_acc, 4))
print("Test Macro F1:", round(f1_macro, 4))
print("Low-CSAT Recall:", round(low_recall, 4))
print("Multiclass ROC-AUC:", roc_auc)
print("Execution time:", round(elapsed_time, 2), "seconds")

print("\nGENERATED FILES")
print("-" * 75)

for path in sorted(OUTPUT_DIR.iterdir()):
    print(path.name)

print("\nSaved model:")
print(model_path)

print("\nAll available results are saved in the outputs folder.")
print("=" * 75)
