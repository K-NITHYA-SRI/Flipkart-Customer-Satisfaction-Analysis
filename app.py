
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Flipkart CSAT Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "Customer_support_data.csv"
)

BINARY_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "flipkart_csat_binary_model.pkl"
)

FIVE_CLASS_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "flipkart_csat_improved_model.pkl"
)

BINARY_OUTPUT = os.path.join(
    BASE_DIR, "outputs", "binary_classification"
)

GENERAL_OUTPUT = os.path.join(
    BASE_DIR, "outputs"
)

EDA_OUTPUT = os.path.join(
    BASE_DIR, "outputs", "eda_charts"
)

# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 1.5rem;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e6eaf0;
    }

    h1, h2, h3 {
        color: #172554;
    }

    section[data-testid="stSidebar"] {
        background-color: #111827;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    if "CSAT Score" in data.columns:
        data["CSAT Score"] = pd.to_numeric(
            data["CSAT Score"], errors="coerce"
        )

    return data


def load_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def load_image(path, title=None):
    if os.path.exists(path):
        if title:
            st.markdown(f"**{title}**")
        st.image(path, use_container_width=True)
        return True
    return False


if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Check data/Customer_support_data.csv")
    st.stop()

df = load_data()

# ============================================================
# 4. SIDEBAR
# ============================================================

st.sidebar.title("📊 Flipkart CSAT")
st.sidebar.caption("Customer Satisfaction Analytics")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Analytics",
        "Model Performance",
        "Customer Prediction",
        "Reports & Downloads"
    ]
)


st.sidebar.divider()

st.sidebar.markdown("""
<div style="
    background: linear-gradient(135deg, #102A43, #243B53);
    padding: 18px 14px;
    border-radius: 12px;
    border: 1px solid #486581;
    text-align: center;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
">
    <div style="
        color: #FFFFFF;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 10px;
    ">
        B.Tech Major Project
    </div>
    <div style="
        color: #EAF2F8;
        font-size: 13px;
        line-height: 1.6;
    ">
        Customer Satisfaction Analysis using Machine Learning
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 5. COMMON DATA
# ============================================================

valid_csat = df["CSAT Score"].dropna()

total_customers = len(df)
satisfied_count = int((valid_csat >= 3).sum())
dissatisfied_count = int((valid_csat <= 2).sum())

satisfaction_rate = (
    satisfied_count / len(valid_csat) * 100
    if len(valid_csat) else 0
)

dissatisfaction_rate = (
    dissatisfied_count / len(valid_csat) * 100
    if len(valid_csat) else 0
)

binary_metrics = load_json(
    os.path.join(BINARY_OUTPUT, "binary_final_metrics.json")
)

five_metrics = load_json(
    os.path.join(GENERAL_OUTPUT, "final_model_metrics.json")
)

# ============================================================
# PAGE 1: DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.title("📊 Flipkart Customer Satisfaction Dashboard")

    st.markdown(
        "### Understand customer experience through data and machine learning."
    )

    st.caption(
        "Interactive analysis of customer support records and CSAT scores."
    )

    st.divider()

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    c2.metric(
        "Satisfied Customers",
        f"{satisfied_count:,}"
    )

    c3.metric(
        "Dissatisfied Customers",
        f"{dissatisfied_count:,}"
    )

    c4.metric(
        "Satisfaction Rate",
        f"{satisfaction_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("CSAT Score Distribution")

        csat_counts = (
            df["CSAT Score"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            csat_counts.index.astype(str),
            csat_counts.values
        )
        ax.set_xlabel("CSAT Score")
        ax.set_ylabel("Number of Customers")
        ax.set_title("Customer Satisfaction Scores")
        ax.grid(axis="y", alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Satisfied vs Dissatisfied")

        labels = ["Satisfied", "Dissatisfied"]
        values = [satisfied_count, dissatisfied_count]

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )
        ax.set_title("Binary Customer Satisfaction")
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("Key Project Findings")

    f1, f2, f3 = st.columns(3)

    f1.info(
        "**Dataset**\n\n"
        f"{total_customers:,} customer support records."
    )

    f2.success(
        "**Satisfaction**\n\n"
        f"{satisfaction_rate:.2f}% of customers "
        "gave a CSAT score of 3 or higher."
    )

    f3.warning(
        "**Dissatisfaction**\n\n"
        f"{dissatisfaction_rate:.2f}% of customers "
        "gave a CSAT score of 1 or 2."
    )

# ============================================================
# PAGE 2: CUSTOMER ANALYTICS
# ============================================================

elif page == "Customer Analytics":

    st.title("📈 Customer Analytics")

    st.write(
        "Explore customer satisfaction across different "
        "support categories and operational factors."
    )

    filtered_df = df.copy()

    filter_columns = [
        "category",
        "channel_name",
        "Customer_City",
        "Agent Shift",
        "Tenure Bucket",
        "Product_category"
    ]

    available_filters = [
        col for col in filter_columns
        if col in filtered_df.columns
    ]

    with st.expander("🔎 Filter Customer Records", expanded=True):

        cols = st.columns(3)

        for i, col in enumerate(available_filters):
            options = sorted(
                filtered_df[col].dropna().astype(str).unique().tolist()
            )

            selected = cols[i % 3].multiselect(
                col,
                options,
                default=[]
            )

            if selected:
                filtered_df = filtered_df[
                    filtered_df[col].astype(str).isin(selected)
                ]

    st.caption(
        f"Showing {len(filtered_df):,} of {len(df):,} records."
    )

    left, right = st.columns(2)

    with left:
        if "category" in filtered_df.columns:
            st.subheader("Customer Issues by Category")

            counts = filtered_df["category"].value_counts().head(12)

            fig, ax = plt.subplots(figsize=(8, 5))
            counts.sort_values().plot(
                kind="barh", ax=ax
            )
            ax.set_xlabel("Number of Records")
            ax.set_ylabel("Category")
            st.pyplot(fig)
            plt.close(fig)

    with right:
        if "channel_name" in filtered_df.columns:
            st.subheader("Support Channel Distribution")

            counts = filtered_df["channel_name"].value_counts()

            fig, ax = plt.subplots(figsize=(8, 5))
            counts.plot(kind="bar", ax=ax)
            ax.set_xlabel("Support Channel")
            ax.set_ylabel("Number of Records")
            ax.tick_params(axis="x", rotation=30)
            st.pyplot(fig)
            plt.close(fig)

    st.divider()

    left, right = st.columns(2)

    with left:
        if "Agent Shift" in filtered_df.columns:
            st.subheader("Customer Satisfaction by Agent Shift")

            shift_scores = (
                filtered_df.groupby("Agent Shift")["CSAT Score"]
                .mean()
                .dropna()
                .sort_values(ascending=False)
            )

            fig, ax = plt.subplots(figsize=(7, 4))
            shift_scores.plot(kind="bar", ax=ax)
            ax.set_ylabel("Average CSAT Score")
            ax.set_xlabel("Agent Shift")
            ax.tick_params(axis="x", rotation=30)
            st.pyplot(fig)
            plt.close(fig)

    with right:
        if "Customer_City" in filtered_df.columns:
            st.subheader("Top Customer Cities")

            city_counts = (
                filtered_df["Customer_City"]
                .value_counts()
                .head(10)
            )

            fig, ax = plt.subplots(figsize=(7, 4))
            city_counts.sort_values().plot(
                kind="barh", ax=ax
            )
            ax.set_xlabel("Number of Records")
            st.pyplot(fig)
            plt.close(fig)

    st.divider()

    if "category" in filtered_df.columns:
        st.subheader("Average CSAT by Issue Category")

        category_scores = (
            filtered_df.groupby("category")["CSAT Score"]
            .mean()
            .dropna()
            .sort_values(ascending=False)
        )

        st.dataframe(
            category_scores.rename("Average CSAT").round(2),
            use_container_width=True
        )

    st.subheader("Filtered Customer Data")
    st.dataframe(
        filtered_df.head(500),
        use_container_width=True
    )

# ============================================================
# PAGE 3: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.write(
        "Evaluation of the five-class and binary "
        "customer satisfaction classification models."
    )

    st.divider()

    st.subheader("Binary Classification – Random Forest")

    if binary_metrics:

        b1, b2, b3, b4 = st.columns(4)

        b1.metric(
            "Accuracy",
            f"{binary_metrics.get('accuracy', 0)*100:.2f}%"
        )

        b2.metric(
            "Precision",
            f"{binary_metrics.get('precision_dissatisfied', 0)*100:.2f}%"
        )

        b3.metric(
            "Recall",
            f"{binary_metrics.get('recall_dissatisfied', 0)*100:.2f}%"
        )

        b4.metric(
            "F1 Score",
            f"{binary_metrics.get('f1_dissatisfied', 0)*100:.2f}%"
        )

        st.write(
            "**Selected model:**",
            binary_metrics.get("selected_model", "Not available")
        )

        st.write(
            "**ROC-AUC:**",
            round(binary_metrics.get("roc_auc", 0), 4)
        )

        st.write(
            "**PR-AUC:**",
            round(binary_metrics.get("pr_auc", 0), 4)
        )

        st.write(
            "**Decision threshold:**",
            round(binary_metrics.get("decision_threshold", 0.5), 2)
        )

        st.divider()

        left, right = st.columns(2)

        with left:
            load_image(
                os.path.join(
                    BINARY_OUTPUT,
                    "binary_confusion_matrix.png"
                ),
                "Binary Confusion Matrix"
            )

        with right:
            load_image(
                os.path.join(
                    BINARY_OUTPUT,
                    "binary_roc_curve.png"
                ),
                "Binary ROC Curve"
            )

        left, right = st.columns(2)

        with left:
            load_image(
                os.path.join(
                    BINARY_OUTPUT,
                    "binary_precision_recall_curve.png"
                ),
                "Precision-Recall Curve"
            )

        with right:
            load_image(
                os.path.join(
                    BINARY_OUTPUT,
                    "binary_feature_importance.png"
                ),
                "Binary Feature Importance"
            )

    else:
        st.warning(
            "Binary metrics file not found. Run the binary "
            "classification script first."
        )

    st.divider()

    st.subheader("Five-Class Classification")

    if five_metrics:
        st.json(five_metrics)
    else:
        st.warning(
            "Five-class metrics JSON was not found."
        )

    load_image(
        os.path.join(
            GENERAL_OUTPUT,
            "03_final_confusion_matrix.png"
        ),
        "Five-Class Confusion Matrix"
    )

    load_image(
        os.path.join(
            GENERAL_OUTPUT,
            "04_feature_importance.png"
        ),
        "Five-Class Feature Importance"
    )

    st.divider()

    st.subheader("Model Comparison")

    comparison_path = os.path.join(
        BINARY_OUTPUT,
        "binary_model_comparison.csv"
    )

    if os.path.exists(comparison_path):
        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison,
            use_container_width=True
        )

    else:
        st.info("Model comparison file not found.")

# ============================================================
# PAGE 4: CUSTOMER PREDICTION
# ============================================================

elif page == "Customer Prediction":

    st.title("🔮 Customer Satisfaction Prediction")

    st.write(
        "Upload a customer support CSV file with the same "
        "input columns used by the training dataset."
    )

    st.info(
        "The binary model predicts whether a customer is "
        "likely to be dissatisfied. The original CSAT score "
        "is not required for prediction."
    )

    if not os.path.exists(BINARY_MODEL_PATH):
        st.error(
            "Binary model not found. Run "
            "flipkart_csat_binary.py first."
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload customer records CSV",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:
                prediction_data = pd.read_csv(uploaded_file)

                package = joblib.load(BINARY_MODEL_PATH)

                model = package["model"]
                threshold = package["threshold"]
                feature_columns = package["feature_columns"]

                # Reproduce feature engineering from training.
                if "Issue_reported at" in prediction_data.columns:

                    reported = pd.to_datetime(
                        prediction_data["Issue_reported at"],
                        errors="coerce"
                    )

                    prediction_data["Reported_Hour"] = reported.dt.hour
                    prediction_data["Reported_Day"] = reported.dt.day
                    prediction_data["Reported_Month"] = reported.dt.month
                    prediction_data["Reported_Weekday"] = reported.dt.dayofweek

                if (
                    "Issue_reported at" in prediction_data.columns
                    and "issue_responded" in prediction_data.columns
                ):

                    reported = pd.to_datetime(
                        prediction_data["Issue_reported at"],
                        errors="coerce"
                    )

                    responded = pd.to_datetime(
                        prediction_data["issue_responded"],
                        errors="coerce"
                    )

                    duration = (
                        responded - reported
                    ).dt.total_seconds() / 60

                    prediction_data[
                        "Issue_Resolution_Time_Minutes"
                    ] = duration.where(duration >= 0)

                excluded = {
                    "CSAT Score",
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

                X_prediction = prediction_data.drop(
                    columns=[
                        c for c in excluded
                        if c in prediction_data.columns
                    ],
                    errors="ignore"
                )

                leakage_keywords = [
                    "csat",
                    "survey",
                    "feedback",
                    "remark",
                    "unique id",
                    "order_id"
                ]

                for col in list(X_prediction.columns):
                    if any(
                        word in col.lower()
                        for word in leakage_keywords
                    ):
                        X_prediction.drop(
                            columns=col,
                            inplace=True
                        )

                for col in X_prediction.select_dtypes(
                    include=["object"]
                ).columns:

                    converted = pd.to_numeric(
                        X_prediction[col],
                        errors="coerce"
                    )

                    if converted.notna().mean() >= 0.90:
                        X_prediction[col] = converted

                # Use exactly the feature columns expected by the model.
                X_prediction = X_prediction.reindex(
                    columns=feature_columns
                )

                probabilities = model.predict_proba(
                    X_prediction
                )[:, 1]

                predictions = (
                    probabilities >= threshold
                ).astype(int)

                result = prediction_data.copy()

                result["Predicted_Dissatisfied"] = predictions

                result["Dissatisfaction_Probability"] = (
                    probabilities
                )

                result["Prediction_Label"] = np.where(
                    predictions == 1,
                    "Dissatisfied",
                    "Satisfied"
                )

                st.success("Predictions generated successfully!")

                total = len(result)
                predicted_dissatisfied = int(
                    (predictions == 1).sum()
                )
                predicted_satisfied = total - predicted_dissatisfied

                p1, p2, p3 = st.columns(3)

                p1.metric("Records Processed", f"{total:,}")
                p2.metric(
                    "Predicted Dissatisfied",
                    f"{predicted_dissatisfied:,}"
                )
                p3.metric(
                    "Predicted Satisfied",
                    f"{predicted_satisfied:,}"
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    result[
                        [
                            "Prediction_Label",
                            "Dissatisfaction_Probability"
                        ]
                    ].join(
                        result[
                            ["Predicted_Dissatisfied"]
                        ]
                    ),
                    use_container_width=True
                )

                csv = result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Prediction Results",
                    data=csv,
                    file_name="flipkart_csat_predictions.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(
                    f"Prediction error: {e}"
                )

                st.info(
                    "Please check that the uploaded CSV contains "
                    "the same feature columns as the training dataset."
                )

# ============================================================
# PAGE 5: REPORTS AND DOWNLOADS
# ============================================================

elif page == "Reports & Downloads":

    st.title("📁 Reports & Downloads")

    st.write(
        "Access your generated model results, analysis "
        "summaries and project charts."
    )

    st.subheader("Binary Classification Reports")

    report_files = [
        "binary_model_comparison.csv",
        "binary_classification_report.csv",
        "binary_test_predictions.csv",
        "binary_feature_importance.csv",
        "binary_final_metrics.json"
    ]

    for filename in report_files:

        path = os.path.join(BINARY_OUTPUT, filename)

        if os.path.exists(path):

            with open(path, "rb") as f:
                file_data = f.read()

            st.download_button(
                label=f"⬇️ Download {filename}",
                data=file_data,
                file_name=filename,
                key=f"download_{filename}"
            )

    st.divider()

    st.subheader("EDA Analysis Summaries")

    summary_files = [
        "group_satisfaction_summary.csv",
        "missing_values_summary.csv"
    ]

    for filename in summary_files:

        path = os.path.join(EDA_OUTPUT, filename)

        if os.path.exists(path):

            with open(path, "rb") as f:
                file_data = f.read()

            st.download_button(
                label=f"⬇️ Download {filename}",
                data=file_data,
                file_name=filename,
                key=f"eda_{filename}"
            )

    st.divider()

    st.subheader("Available EDA Charts")

    if os.path.isdir(EDA_OUTPUT):

        images = [
            f for f in os.listdir(EDA_OUTPUT)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        if images:

            selected_image = st.selectbox(
                "Select a chart",
                sorted(images)
            )

            load_image(
                os.path.join(EDA_OUTPUT, selected_image)
            )

        else:
            st.info("No EDA charts found.")

    else:
        st.info("EDA charts folder not found.")

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    "<center>Flipkart Customer Satisfaction Analysis | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
