# Flipkart Customer Satisfaction Analysis Using Machine Learning

An end-to-end Machine Learning project that analyzes customer satisfaction patterns and predicts customer dissatisfaction using classification algorithms and an interactive Streamlit dashboard.

## Project Overview

Customer satisfaction is an important factor in improving customer experience and service quality. This project analyzes customer support data to identify satisfaction patterns, explore operational factors, and predict potentially dissatisfied customers.

The project includes data preprocessing, exploratory data analysis, machine learning model development, evaluation, and an interactive dashboard.

## Key Features

- Exploratory Data Analysis (EDA)
- Customer satisfaction distribution analysis
- Customer analytics across different categories
- Multiclass CSAT prediction (ratings 1–5)
- Binary classification of satisfied and dissatisfied customers
- Model comparison and evaluation
- Feature importance analysis
- Interactive Streamlit dashboard
- Customer prediction and downloadable reports

## Dataset

- Total records: 85,907
- Total columns: 20
- Target variable: CSAT
- CSAT ratings: 1 to 5

The original dataset is not included in this repository because of potential privacy and data-sharing restrictions.

Place your authorized dataset at:

`data/Customer_support_data.csv`

## Machine Learning Models

The project explores multiple classification algorithms, including:

- Logistic Regression
- Random Forest
- Extra Trees

### Binary Classification

The target is grouped into:

- Satisfied: CSAT ratings 3, 4, and 5
- Dissatisfied: CSAT ratings 1 and 2

Final Random Forest test results:

| Metric | Result |
|---|---:|
| Accuracy | 62.94% |
| Balanced Accuracy | 62.36% |
| Dissatisfied Precision | 22.17% |
| Dissatisfied Recall | 61.53% |
| Dissatisfied F1-score | 32.60% |
| ROC-AUC | 67.52% |
| PR-AUC | 26.81% |

The model identifies approximately 61.53% of dissatisfied customers in the test set. Its relatively low precision indicates that some satisfied customers are also incorrectly flagged. This is an important limitation to consider before real-world use.

### Multiclass Classification

The multiclass model predicts CSAT ratings from 1 to 5.

| Metric | Result |
|---|---:|
| Accuracy | 47.05% |
| Balanced Accuracy | 24.66% |
| Macro F1-score | 23.21% |
| Weighted F1-score | 51.05% |

The dataset has a strong imbalance toward rating 5, which makes minority-class prediction challenging.

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Jupyter Notebook

## Project Structure

```text
Flipkart_CSAT_Project/
¦
+-- data/
¦   +-- README.md
¦
+-- models/
¦
+-- notebooks/
¦   +-- Flipkart_Customer_Satisfaction_Analysis.ipynb
¦
+-- outputs/
¦   +-- binary_classification/
¦   +-- eda_charts/
¦
+-- screenshots/
¦
+-- app.py
+-- flipkart_csat_binary.py
+-- flipkart_csat_charts.py
+-- flipkart_csat_final.py
+-- flipkart_csat_improved.py
+-- chat_with_pdf.py
+-- requirements.txt
+-- .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Flipkart_CSAT_Project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the dataset

Place your authorized dataset inside the `data` folder:

`data/Customer_support_data.csv`

### 6. Run the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## Dashboard Modules

1. Dashboard Overview
2. Customer Analytics
3. Model Performance
4. Customer Prediction
5. Reports & Downloads

## Screenshots

Screenshots of the interactive dashboard will be added here.

## Future Improvements

- Improve prediction performance for minority CSAT classes.
- Experiment with advanced ensemble algorithms.
- Add explainable AI using SHAP.
- Introduce real-time customer feedback analysis.
- Improve model precision and calibration.
- Deploy the dashboard to a cloud platform.

## Disclaimer

This is an academic machine learning project. Model predictions are experimental and should not be treated as definitive assessments of individual customers.

Dataset provenance and permissions should be verified before redistribution or production use.

## Author

B.Tech Computer Engineering Major Project

