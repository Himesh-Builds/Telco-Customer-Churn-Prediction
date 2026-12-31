# ChurnGuard – Customer Churn Intelligence

A minimal, clean Streamlit frontend for **Telco Customer Churn Prediction**, powered by your pre-trained `Tuned Stacking Classifier` and `Tuned Random Forest` models and exact training preprocessing pipeline.

## Pages

1. **Dashboard**: Displays total predictions, predicted churn customers, predicted non-churn customers, churn percentage, and a churn vs non-churn donut chart from actual session predictions.
2. **Prediction**: Combined page with two tabs:
   - **Single prediction**: Validated customer input form returning `Churn` / `No Churn` and churn probability.
   - **Batch prediction**: CSV upload, data preview, strict validation, bulk scoring (`Predicted_Churn`, `Churn_Probability`), and CSV download.
3. **Model Information**: Displays held-out test metrics (Accuracy, Precision, Recall, F1-score) for both trained models with an interactive model selector.

## Project Structure

```text
churnguard/
├── .streamlit/
│   └── config.toml
├── app.py
├── app_pages/
│   ├── 1_dashboard.py
│   ├── 2_prediction.py
│   └── 3_model_information.py
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   └── prediction.py
├── models/
│   ├── tuned_stacking_model.pkl
│   ├── tuned_random_forest_model.pkl
│   ├── onehot_encoder.pkl
│   ├── standard_scaler.pkl
│   ├── categorical_columns.pkl
│   ├── numerical_columns.pkl
│   └── service_columns.pkl
├── requirements.txt
└── README.md
```

## Run Locally

```bash
cd churnguard
pip install -r requirements.txt
streamlit run app.py
```
