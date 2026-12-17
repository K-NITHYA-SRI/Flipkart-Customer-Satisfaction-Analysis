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
git clone https://github.com/K-NITHYA-SRI/Flipkart-Customer-Satisfaction-Analysis.git
cd Flipkart-Customer-Satisfaction-Analysis
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the authorized dataset at:

```text
data/Customer_support_data.csv
```

See `data/README.md` for dataset instructions.

### 5. Train the machine learning models

Run the following scripts from the project root:

```bash
python flipkart_csat_binary.py
python flipkart_csat_final.py
```

These scripts generate the trained model files inside the `models/` directory:

- `flipkart_csat_binary_model.pkl`
- `flipkart_csat_improved_model.pkl`

The trained model files are excluded from GitHub because of their large size. They must be generated locally before using the dashboard.

### 6. Launch the Streamlit dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.
