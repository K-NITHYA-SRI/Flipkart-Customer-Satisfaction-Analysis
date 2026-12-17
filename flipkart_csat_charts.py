
# ================================================================
# FLIPKART CUSTOMER SATISFACTION - EDA & VISUALIZATION
# Generates up to 20 meaningful charts and analysis summaries
# ================================================================

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Customer_support_data.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "eda_charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 70)
print("FLIPKART CUSTOMER SATISFACTION - DATA ANALYSIS")
print("=" * 70)

# ------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------

print("\n[1/6] Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, low_memory=False)

TARGET = "CSAT Score"

if TARGET not in df.columns:
    raise ValueError("CSAT Score column is missing.")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df[df[TARGET].isin([1, 2, 3, 4, 5])].copy()
df[TARGET] = df[TARGET].astype(int)

print("Dataset shape:", df.shape)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# ------------------------------------------------
# 3. HELPER FUNCTIONS
# ------------------------------------------------

chart_number = 0
generated_charts = []

def save_chart(filename):
    global chart_number

    chart_number += 1
    path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    generated_charts.append(filename)
    print(f"Chart {chart_number}: {filename}")


def count_chart(column, title, filename, top_n=15):
    if column not in df.columns:
        return

    values = df[column].fillna("Missing").astype(str)
    top_values = values.value_counts().head(top_n).index
    plot_df = values[values.isin(top_values)].value_counts()

    if plot_df.empty:
        return

    plt.figure(figsize=(11, 6))
    sns.barplot(
        x=plot_df.values,
        y=plot_df.index,
        orient="h"
    )
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Number of Records")
    plt.ylabel(column)
    save_chart(filename)


def average_csat_chart(column, title, filename, top_n=15):
    if column not in df.columns:
        return

    temp = df[[column, TARGET]].copy()
    temp[column] = temp[column].fillna("Missing").astype(str)

    counts = temp[column].value_counts()
    selected = counts.head(top_n).index

    temp = temp[temp[column].isin(selected)]

    grouped = (
        temp.groupby(column, observed=True)[TARGET]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=True)
    )

    if grouped.empty:
        return

    plt.figure(figsize=(11, 6))
    sns.barplot(
        x=grouped["mean"],
        y=grouped.index,
        orient="h"
    )

    plt.axvline(
        df[TARGET].mean(),
        linestyle="--",
        label=f"Overall average: {df[TARGET].mean():.2f}"
    )

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Average CSAT Score")
    plt.ylabel(column)
    plt.xlim(1, 5)
    plt.legend()
    save_chart(filename)


# ------------------------------------------------
# 4. DATA CLEANING AND FEATURE ENGINEERING
# ------------------------------------------------

print("\n[2/6] Preparing analysis features...")

reported_col = next(
    (c for c in df.columns
     if str(c).strip().lower() in [
         "issue_reported at", "issue_reported_at",
         "issue_reported", "reported_at"
     ]),
    None
)

responded_col = next(
    (c for c in df.columns
     if str(c).strip().lower() in [
         "issue_responded", "issue_responded_at",
         "issue_responded at", "responded_at"
     ]),
    None
)

order_date_col = next(
    (c for c in df.columns
     if str(c).strip().lower() in [
         "order_date_time", "order_datetime", "order_date"
     ]),
    None
)

if reported_col:
    df[reported_col] = pd.to_datetime(
        df[reported_col], errors="coerce"
    )

if responded_col:
    df[responded_col] = pd.to_datetime(
        df[responded_col], errors="coerce"
    )

if reported_col and responded_col:
    df["Resolution_Time_Minutes"] = (
        df[responded_col] - df[reported_col]
    ).dt.total_seconds() / 60

    df.loc[
        (df["Resolution_Time_Minutes"] < 0)
        | (df["Resolution_Time_Minutes"] > 43200),
        "Resolution_Time_Minutes"
    ] = np.nan

    print("Resolution time feature created.")

if order_date_col:
    df[order_date_col] = pd.to_datetime(
        df[order_date_col], errors="coerce"
    )

    df["Order_Month"] = df[order_date_col].dt.month
    df["Order_Day"] = df[order_date_col].dt.dayofweek

# ------------------------------------------------
# 5. GENERATE 20 CHARTS
# ------------------------------------------------

print("\n[3/6] Generating charts...")

# CHART 1: Overall CSAT distribution

plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x=TARGET,
    order=[1, 2, 3, 4, 5]
)
plt.title("1. Customer Satisfaction Score Distribution")
plt.xlabel("CSAT Score")
plt.ylabel("Number of Customers")
save_chart("01_csat_distribution.png")


# CHART 2: CSAT percentage distribution

plt.figure(figsize=(8, 5))
percentage = (
    df[TARGET].value_counts(normalize=True)
    .reindex([1, 2, 3, 4, 5]) * 100
)

sns.barplot(x=percentage.index, y=percentage.values)
plt.title("2. CSAT Percentage Distribution")
plt.xlabel("CSAT Score")
plt.ylabel("Percentage of Customers (%)")
save_chart("02_csat_percentage.png")


# CHART 3: Category distribution

count_chart(
    "category",
    "3. Customer Issues by Category",
    "03_category_distribution.png"
)


# CHART 4: Sub-category distribution

count_chart(
    "Sub-category",
    "4. Customer Issues by Sub-category",
    "04_subcategory_distribution.png"
)


# CHART 5: Contact channel distribution

count_chart(
    "channel_name",
    "5. Customer Contact Channel Distribution",
    "05_channel_distribution.png"
)


# CHART 6: Product category distribution

count_chart(
    "Product_category",
    "6. Product Category Distribution",
    "06_product_distribution.png"
)


# CHART 7: Top 15 customer cities

count_chart(
    "Customer_City",
    "7. Top Customer Cities",
    "07_top_cities.png"
)


# CHART 8: Top 15 agents by number of cases

count_chart(
    "Agent_name",
    "8. Top Agents by Number of Cases",
    "08_agent_case_volume.png"
)


# CHART 9: Supervisor case distribution

count_chart(
    "Supervisor",
    "9. Cases Handled by Supervisors",
    "09_supervisor_distribution.png"
)


# CHART 10: Manager case distribution

count_chart(
    "Manager",
    "10. Cases Handled by Managers",
    "10_manager_distribution.png"
)


# CHART 11: Agent shift distribution

count_chart(
    "Agent Shift",
    "11. Customer Support Cases by Agent Shift",
    "11_shift_distribution.png"
)


# CHART 12: Agent tenure distribution

count_chart(
    "Tenure Bucket",
    "12. Customer Support Agent Tenure",
    "12_tenure_distribution.png"
)


# CHART 13: Item price distribution

if "Item_price" in df.columns:
    price = pd.to_numeric(df["Item_price"], errors="coerce").dropna()

    if not price.empty:
        plt.figure(figsize=(9, 5))
        sns.histplot(price, bins=40, kde=True)
        plt.title("13. Distribution of Item Prices")
        plt.xlabel("Item Price")
        plt.ylabel("Number of Records")
        save_chart("13_item_price_distribution.png")


# CHART 14: Item price by CSAT

if "Item_price" in df.columns:
    temp = df[["Item_price", TARGET]].copy()
    temp["Item_price"] = pd.to_numeric(
        temp["Item_price"], errors="coerce"
    )
    temp = temp.dropna()

    if not temp.empty:
        plt.figure(figsize=(9, 5))
        sns.boxplot(
            data=temp,
            x=TARGET,
            y="Item_price"
        )
        plt.title("14. Item Price Across CSAT Scores")
        plt.xlabel("CSAT Score")
        plt.ylabel("Item Price")
        save_chart("14_price_by_csat.png")


# CHART 15: Average CSAT by category

average_csat_chart(
    "category",
    "15. Average CSAT Score by Issue Category",
    "15_average_csat_category.png"
)


# CHART 16: Average CSAT by channel

average_csat_chart(
    "channel_name",
    "16. Average CSAT Score by Contact Channel",
    "16_average_csat_channel.png"
)


# CHART 17: Average CSAT by shift

average_csat_chart(
    "Agent Shift",
    "17. Average CSAT Score by Agent Shift",
    "17_average_csat_shift.png"
)


# CHART 18: Average CSAT by tenure

average_csat_chart(
    "Tenure Bucket",
    "18. Average CSAT Score by Agent Tenure",
    "18_average_csat_tenure.png"
)


# CHART 19: Issue resolution time distribution

if "Resolution_Time_Minutes" in df.columns:
    resolution = df["Resolution_Time_Minutes"].dropna()

    if not resolution.empty:
        plt.figure(figsize=(10, 5))
        sns.histplot(
            resolution.clip(upper=resolution.quantile(0.99)),
            bins=40,
            kde=True
        )
        plt.title("19. Issue Resolution Time Distribution")
        plt.xlabel("Resolution Time (Minutes)")
        plt.ylabel("Number of Cases")
        save_chart("19_resolution_time_distribution.png")


# CHART 20: Resolution time by CSAT

if "Resolution_Time_Minutes" in df.columns:
    temp = df[["Resolution_Time_Minutes", TARGET]].dropna()

    if not temp.empty:
        upper = temp["Resolution_Time_Minutes"].quantile(0.99)
        temp = temp[temp["Resolution_Time_Minutes"] <= upper]

        plt.figure(figsize=(10, 5))
        sns.boxplot(
            data=temp,
            x=TARGET,
            y="Resolution_Time_Minutes"
        )
        plt.title("20. Resolution Time Across CSAT Scores")
        plt.xlabel("CSAT Score")
        plt.ylabel("Resolution Time (Minutes)")
        save_chart("20_resolution_time_by_csat.png")


# ------------------------------------------------
# 6. GENERATE ANALYSIS SUMMARIES
# ------------------------------------------------

print("\n[4/6] Creating statistical summaries...")

# CSAT summary

csat_summary = (
    df[TARGET]
    .value_counts()
    .sort_index()
    .rename_axis("CSAT_Score")
    .reset_index(name="Customer_Count")
)

csat_summary["Percentage"] = (
    csat_summary["Customer_Count"] / len(df) * 100
)

csat_summary.to_csv(
    OUTPUT_DIR / "csat_distribution_summary.csv",
    index=False
)

# Average satisfaction by important groups

group_columns = [
    "category",
    "Sub-category",
    "channel_name",
    "Product_category",
    "Customer_City",
    "Agent Shift",
    "Tenure Bucket",
    "Agent_name",
    "Supervisor",
    "Manager"
]

summary_frames = []

for column in group_columns:
    if column in df.columns:
        grouped = (
            df.groupby(column, dropna=False)[TARGET]
            .agg(["count", "mean"])
            .reset_index()
        )

        grouped.columns = [
            "Group",
            "Customer_Count",
            "Average_CSAT"
        ]

        grouped.insert(0, "Dimension", column)
        summary_frames.append(grouped)

if summary_frames:
    group_summary = pd.concat(
        summary_frames,
        ignore_index=True
    )

    group_summary.to_csv(
        OUTPUT_DIR / "group_satisfaction_summary.csv",
        index=False
    )

# Numeric correlation analysis

numeric_df = df.select_dtypes(include=np.number)

if TARGET in numeric_df.columns and numeric_df.shape[1] >= 2:
    correlation = numeric_df.corr()

    correlation.to_csv(
        OUTPUT_DIR / "numeric_correlation.csv"
    )

    plt.figure(figsize=(11, 8))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )
    plt.title("Numeric Feature Correlation Heatmap")
    save_chart("21_correlation_heatmap.png")


# Missing value summary

missing = (
    df.isnull().mean() * 100
).sort_values(ascending=False)

missing_summary = missing.reset_index()
missing_summary.columns = ["Column", "Missing_Percentage"]

missing_summary.to_csv(
    OUTPUT_DIR / "missing_values_summary.csv",
    index=False
)

# ------------------------------------------------
# 7. PRINT KEY FINDINGS
# ------------------------------------------------

print("\n[5/6] KEY DATASET FINDINGS")

print("\nDATASET OVERVIEW")
print("-" * 50)
print("Total customer records:", len(df))
print("Total features:", len(df.columns))
print("Average CSAT:", round(df[TARGET].mean(), 3))
print("Median CSAT:", df[TARGET].median())

print("\nCSAT CLASS DISTRIBUTION")
print(csat_summary.to_string(index=False))

print("\nLOW CSAT CUSTOMERS")
low_csat_count = df[df[TARGET].isin([1, 2])].shape[0]

print("Customers with CSAT 1 or 2:", low_csat_count)
print(
    "Percentage:",
    round(low_csat_count / len(df) * 100, 2),
    "%"
)

print("\nTOP ISSUE CATEGORIES")
if "category" in df.columns:
    print(df["category"].value_counts().head(10).to_string())

print("\nAVERAGE CSAT BY CHANNEL")
if "channel_name" in df.columns:
    print(
        df.groupby("channel_name")[TARGET]
        .agg(["count", "mean"])
        .sort_values("mean")
        .round(3)
        .to_string()
    )

print("\nMISSING VALUES")
print(missing_summary.head(10).to_string(index=False))

if "Resolution_Time_Minutes" in df.columns:
    print("\nAVERAGE RESOLUTION TIME:")
    print(
        round(df["Resolution_Time_Minutes"].mean(), 2),
        "minutes"
    )

# ------------------------------------------------
# 8. COMPLETION
# ------------------------------------------------

print("\n[6/6] ANALYSIS COMPLETED")

print("=" * 70)
print("FLIPKART CSAT VISUALIZATION COMPLETED")
print("=" * 70)

print("\nCharts generated:", len(generated_charts))

print("\nOUTPUT LOCATION:")
print(OUTPUT_DIR)

print("\nGENERATED CHARTS:")
for chart in generated_charts:
    print(" -", chart)

print("\nANALYSIS FILES:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(" -", file.name)

print("\nAll available charts and summaries have been saved.")
print("=" * 70)
