
import os
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

START_TIME = time.time()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Customer_support_data.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "binary_classification")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET = "CSAT Score"
RANDOM_STATE = 42

print("=" * 70)
print("FLIPKART CUSTOMER SATISFACTION - BINARY CLASSIFICATION")
print("=" * 70)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n[1/10] Loading dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET]).copy()

df = df[df[TARGET].isin([1, 2, 3, 4, 5])].copy()

# Dissatisfied = CSAT 1 or 2
# Satisfied = CSAT 3, 4 or 5
df["Dissatisfied"] = df[TARGET].isin([1, 2]).astype(int)

print("\nBinary target distribution:")
print(df["Dissatisfied"].value_counts().sort_index())

print("\nTarget meaning:")
print("0 = Satisfied (CSAT 3, 4, 5)")
print("1 = Dissatisfied (CSAT 1, 2)")

# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

print("\n[2/10] Feature engineering...")

if "Issue_reported at" in df.columns:
    reported = pd.to_datetime(
        df["Issue_reported at"], errors="coerce"
    )

    df["Reported_Hour"] = reported.dt.hour
    df["Reported_Day"] = reported.dt.day
    df["Reported_Month"] = reported.dt.month
    df["Reported_Weekday"] = reported.dt.dayofweek

if (
    "Issue_reported at" in df.columns
    and "issue_responded" in df.columns
):
    reported = pd.to_datetime(
        df["Issue_reported at"], errors="coerce"
    )
    responded = pd.to_datetime(
        df["issue_responded"], errors="coerce"
    )

    duration = (responded - reported).dt.total_seconds() / 60

    df["Issue_Resolution_Time_Minutes"] = duration.where(
        duration >= 0
    )

# ============================================================
# 4. REMOVE LEAKAGE AND IDENTIFIER COLUMNS
# ============================================================

print("\n[3/10] Preparing features...")

exclude_columns = {
    TARGET,
    "Dissatisfied",
    "Unique id",
    "Order_id",
    "Customer Remarks",
    "CSAT Remarks",
    "Customer_CSAT_Score",
    "Survey_response_Date",
    "Issue_reported at",
    "issue_responded"
}

X = df.drop(
    columns=[c for c in exclude_columns if c in df.columns],
    errors="ignore"
)

y = df["Dissatisfied"]

# Remove columns that may reveal the final satisfaction outcome.
leakage_keywords = [
    "csat",
    "survey",
    "feedback",
    "remark",
    "unique id",
    "order_id"
]

for col in list(X.columns):
    if any(word in col.lower() for word in leakage_keywords):
        X.drop(columns=col, inplace=True)

# Convert numeric-looking text columns to numeric.
for col in X.select_dtypes(include=["object"]).columns:
    converted = pd.to_numeric(X[col], errors="coerce")

    if converted.notna().mean() >= 0.90:
        X[col] = converted

# Remove columns that are entirely missing, mostly missing or constant.
drop_columns = []

for col in X.columns:
    missing_ratio = X[col].isna().mean()

    if missing_ratio > 0.90 or X[col].nunique(dropna=True) <= 1:
        drop_columns.append(col)

X.drop(columns=drop_columns, inplace=True)

if X.shape[1] == 0:
    raise ValueError("No usable features remain after preprocessing.")

print("Features selected:", X.shape[1])
print("Removed columns:", drop_columns)

# ============================================================
# 5. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n[4/10] Splitting dataset...")

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))

# ============================================================
# 6. PREPROCESSING PIPELINE
# ============================================================

print("\n[5/10] Building preprocessing pipeline...")

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=True
    )),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=20,
        max_categories=50
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# ============================================================
# 7. MODEL COMPARISON
# ============================================================

print("\n[6/10] Training classification models...")

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1500,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=10,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        min_samples_split=10,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
}

comparison_results = []
fitted_models = {}
threshold_results = {}

thresholds = np.arange(0.10, 0.81, 0.01)

for model_name, classifier in models.items():

    print("\nTraining:", model_name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    validation_probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    best_threshold = 0.50
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    validation_predictions = (
        validation_probabilities >= best_threshold
    ).astype(int)

    precision = precision_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    try:
        pr_auc = average_precision_score(
            y_validation,
            validation_probabilities
        )
    except ValueError:
        pr_auc = 0

    comparison_results.append({
        "Model": model_name,
        "Threshold": best_threshold,
        "Accuracy": accuracy_score(
            y_validation, validation_predictions
        ),
        "Precision": precision,
        "Recall": recall,
        "F1 Score": best_f1,
        "Balanced Accuracy": balanced_accuracy_score(
            y_validation, validation_predictions
        ),
        "PR-AUC": pr_auc
    })

    fitted_models[model_name] = pipeline
    threshold_results[model_name] = best_threshold

    print("Best threshold:", round(best_threshold, 2))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(best_f1, 4))
    print("PR-AUC:", round(pr_auc, 4))

# Save comparison.
comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by=["F1 Score", "Recall"],
    ascending=False
)

comparison_path = os.path.join(
    OUTPUT_DIR,
    "binary_model_comparison.csv"
)

comparison_df.to_csv(comparison_path, index=False)

print("\nMODEL COMPARISON:")
print(comparison_df.to_string(index=False))

# ============================================================
# 8. FINAL MODEL TRAINING
# ============================================================

print("\n[7/10] Selecting and training final model...")

best_model_name = comparison_df.iloc[0]["Model"]
best_threshold = threshold_results[best_model_name]

print("Selected model:", best_model_name)
print("Selected threshold:", round(best_threshold, 2))

X_final_train = pd.concat([X_train, X_validation])
y_final_train = pd.concat([y_train, y_validation])

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", models[best_model_name])
])

final_model.fit(X_final_train, y_final_train)

# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

print("\n[8/10] Evaluating on untouched test data...")

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(
    y_test, test_predictions, zero_division=0
)
recall = recall_score(
    y_test, test_predictions, zero_division=0
)
f1 = f1_score(
    y_test, test_predictions, zero_division=0
)
balanced_accuracy = balanced_accuracy_score(
    y_test, test_predictions
)
roc_auc = roc_auc_score(y_test, test_probabilities)
pr_auc = average_precision_score(y_test, test_probabilities)

metrics = {
    "selected_model": best_model_name,
    "decision_threshold": float(best_threshold),
    "accuracy": float(accuracy),
    "precision_dissatisfied": float(precision),
    "recall_dissatisfied": float(recall),
    "f1_dissatisfied": float(f1),
    "balanced_accuracy": float(balanced_accuracy),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "test_records": int(len(y_test))
}

print("\nFINAL TEST RESULTS")
print("=" * 50)
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Satisfied", "Dissatisfied"],
    zero_division=0
))

# Save report.
report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Satisfied", "Dissatisfied"],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    os.path.join(
        OUTPUT_DIR,
        "binary_classification_report.csv"
    )
)

# Save test predictions.
prediction_df = pd.DataFrame({
    "Actual_Dissatisfied": y_test.values,
    "Predicted_Dissatisfied": test_predictions,
    "Dissatisfied_Probability": test_probabilities,
    "Actual_CSAT_Score": df.loc[y_test.index, TARGET].values
})

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "binary_test_predictions.csv"
    ),
    index=False
)

# ============================================================
# 10. VISUALIZATIONS AND MODEL SAVING
# ============================================================

print("\n[9/10] Generating charts...")

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))
plt.imshow(cm)
plt.title("Binary CSAT - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks([0, 1], ["Satisfied", "Dissatisfied"])
plt.yticks([0, 1], ["Satisfied", "Dissatisfied"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center", va="center"
        )

plt.colorbar()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "binary_confusion_matrix.png"),
    dpi=300
)
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, test_probabilities)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Binary CSAT - ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "binary_roc_curve.png"),
    dpi=300
)
plt.close()

# Precision-Recall Curve
pr_precision, pr_recall, _ = precision_recall_curve(
    y_test,
    test_probabilities
)

plt.figure(figsize=(7, 5))
plt.plot(pr_recall, pr_precision, label=f"PR-AUC = {pr_auc:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Binary CSAT - Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "binary_precision_recall_curve.png"
    ),
    dpi=300
)
plt.close()

# Feature importance for tree-based models
classifier = final_model.named_steps["classifier"]

if hasattr(classifier, "feature_importances_"):

    feature_names = (
        final_model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).head(20)

    importance_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "binary_feature_importance.csv"
        ),
        index=False
    )

    plt.figure(figsize=(10, 7))
    plt.barh(
        importance_df["Feature"][::-1],
        importance_df["Importance"][::-1]
    )
    plt.title("Top 20 Important Features - Binary CSAT")
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "binary_feature_importance.png"
        ),
        dpi=300
    )
    plt.close()

# Save final metrics.
with open(
    os.path.join(OUTPUT_DIR, "binary_final_metrics.json"),
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Save model package.
model_package = {
    "model": final_model,
    "threshold": float(best_threshold),
    "model_name": best_model_name,
    "feature_columns": X.columns.tolist(),
    "class_mapping": {
        0: "Satisfied (CSAT 3, 4, 5)",
        1: "Dissatisfied (CSAT 1, 2)"
    }
}

model_path = os.path.join(
    MODEL_DIR,
    "flipkart_csat_binary_model.pkl"
)

joblib.dump(model_package, model_path)

# Verify saved model.
loaded_package = joblib.load(model_path)

sample_predictions = loaded_package["model"].predict(
    X_test.head(5)
)

print("\nModel reload verification successful.")
print("Sample predictions:", sample_predictions)

# ============================================================
# COMPLETION
# ============================================================

elapsed_time = time.time() - START_TIME

print("\n" + "=" * 70)
print("ALL BINARY CLASSIFICATION TASKS COMPLETED")
print("=" * 70)

print("Best model:", best_model_name)
print("Test F1 Score:", round(f1, 4))
print("Test Recall:", round(recall, 4))
print("Test PR-AUC:", round(pr_auc, 4))
print("Execution time:", round(elapsed_time, 2), "seconds")

print("\nModel saved:")
print(model_path)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)

print("\n" + "=" * 70)
