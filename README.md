# ChurnGuard | Telco Customer Churn Prediction

A Machine Learning project that predicts customer churn in the telecommunications industry using customer demographics, service usage, and account information. Built with Python, Scikit-learn, and Streamlit.

## Overview

ChurnGuard aims to identify customers who are likely to discontinue their services. The project follows an end-to-end Machine Learning workflow, from exploratory data analysis and preprocessing to model evaluation and interactive prediction.

## Dataset

- **Source:** Telco Customer Churn Dataset
- **Records:** 7,043 customers
- **Features:** 20 input features + 1 target variable
- **Target:** `Churn` (Yes / No)
- **Problem Type:** Binary Classification

## Workflow

- Exploratory Data Analysis (EDA)
- Data Cleaning and Missing Value Handling
- Feature Engineering
- Train-Test Split
- One-Hot Encoding
- Standard Scaling
- Model Training and Comparison
- Hyperparameter Tuning
- Ensemble Learning
- Model Saving using Joblib
- Streamlit Application Development

## Exploratory Data Analysis

EDA was performed to understand customer behavior and identify churn patterns.

Key findings:
- Customers with month-to-month contracts show higher churn tendencies.
- Customers with shorter tenure are more likely to churn.
- Customers without Online Security and Tech Support show higher churn tendencies.
- `TotalCharges` contained 11 blank values, associated with customers having zero tenure.

## Feature Engineering

**TenureGroup:** Categorizes customer tenure into New, Medium, Long, and Very Long groups.

**TotalServices:** Represents the total number of subscribed services for each customer.

## Machine Learning Models

The following algorithms were implemented and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- XGBoost
- Gradient Boosting
- AdaBoost
- Soft Voting Classifier
- Stacking Classifier

Hyperparameter tuning was performed using cross-validation.

## Model Performance

Reported test-set performance for the churn class (1):

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Tuned Random Forest | 77.00% | 55% | 76% | **0.64** |
| Tuned Stacking | 77.57% | 56% | 73% | 0.63 |
| Soft Voting | 78.14% | 57% | 70% | 0.63 |
| Tuned Logistic Regression | 74.39% | 51% | 79% | 0.62 |
| Tuned XGBoost | 80.01% | 66% | 51% | 0.57 |

The Tuned Random Forest achieved the highest reported churn-class F1-score, while the Tuned Stacking Classifier was also retained for application use.

## Streamlit Application

ChurnGuard includes an interactive web application with:

- **Dashboard:** Customer churn overview and key metrics
- **Prediction:** Single-customer and batch CSV prediction
- **Model Information:** Model performance and preprocessing details

## Technologies Used

`Python` `Pandas` `NumPy` `Matplotlib` `Seaborn` `Scikit-learn` `XGBoost` `Joblib` `Streamlit` `SQLite` `Jupyter Notebook`

## Project Structure

```text
ChurnGuard/
├── Churn_Guard_Sectioned.ipynb
├── app.py
├── models/
├── data/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Usage

```bash
git clone https://github.com/himeshpatil7249/Telco-Customer-Churn-Prediction.git
cd Telco-Customer-Churn-Prediction

pip install -r requirements.txt

python -m streamlit run app.py
```

## Future Improvements

- Model explainability using SHAP
- Improved hyperparameter optimization
- Customer retention recommendation system
- Cloud deployment
- Performance monitoring

## Disclaimer

This project is intended for educational and demonstration purposes. Model predictions are not guaranteed to represent actual customer behavior.

## Author

**Himesh**

GitHub: [himeshpatil7249](https://github.com/himeshpatil7249)
