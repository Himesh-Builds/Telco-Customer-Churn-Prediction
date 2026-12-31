"""Combined Single and Batch Churn Prediction page using the shared ML pipeline."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import pandas as pd
import streamlit as st

from utils.prediction import (
    DEFAULT_MODEL_KEY,
    MODEL_REGISTRY,
    load_trained_model,
    predict_churn,
)
from utils.preprocessing import (
    PreprocessingArtifacts,
    load_preprocessing_artifacts,
    preprocess_features,
    validate_batch_dataframe,
    validate_single_input,
)


@st.cache_resource(show_spinner="Loading preprocessing artifacts...")
def get_artifacts() -> PreprocessingArtifacts:
    return load_preprocessing_artifacts()


@st.cache_resource(show_spinner="Loading trained model...")
def get_model(model_key: str, expected_n_features: int) -> Any:
    return load_trained_model(model_key, expected_n_features=expected_n_features)


active_key = st.session_state.get("selected_model_key", DEFAULT_MODEL_KEY)
active_spec = MODEL_REGISTRY[active_key]
st.caption(f"Scoring with **{active_spec.display_name}**.")

try:
    artifacts = get_artifacts()
    model = get_model(active_key, artifacts.expected_feature_count)
except Exception as exc:
    st.error(f"Failed to load model or preprocessing artifacts: {exc}", title="Model load error")
    st.stop()

single_tab, batch_tab = st.tabs(
    ["Single prediction", "Batch prediction"],
    on_change="rerun",
    key="prediction_tabs",
)

if single_tab.open:
    with single_tab:
        c_info, c_svc, c_acct = st.columns(3, gap="medium")

        with c_info:
            with st.container(border=True):
                st.subheader("Customer information")
                gender = st.selectbox("Gender", ["Female", "Male"], key="sp_gender")
                senior = st.selectbox("Senior citizen", ["No", "Yes"], key="sp_senior")
                partner = st.selectbox("Partner", ["No", "Yes"], key="sp_partner")
                dependents = st.selectbox("Dependents", ["No", "Yes"], key="sp_dependents")
                tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12, key="sp_tenure")

        with c_svc:
            with st.container(border=True):
                st.subheader("Services")
                phone_service = st.selectbox("Phone service", ["Yes", "No"], key="sp_phone")
                if phone_service == "No":
                    multiple_lines = st.selectbox(
                        "Multiple lines",
                        ["No phone service"],
                        disabled=True,
                        key="sp_multi_disabled",
                    )
                else:
                    multiple_lines = st.selectbox("Multiple lines", ["No", "Yes"], key="sp_multi")

                internet_service = st.selectbox(
                    "Internet service",
                    ["Fiber optic", "DSL", "No"],
                    key="sp_internet",
                )
                if internet_service == "No":
                    online_security = st.selectbox("Online security", ["No internet service"], disabled=True, key="sp_os_dis")
                    online_backup = st.selectbox("Online backup", ["No internet service"], disabled=True, key="sp_ob_dis")
                    device_protection = st.selectbox("Device protection", ["No internet service"], disabled=True, key="sp_dp_dis")
                    tech_support = st.selectbox("Tech support", ["No internet service"], disabled=True, key="sp_ts_dis")
                    streaming_tv = st.selectbox("Streaming TV", ["No internet service"], disabled=True, key="sp_tv_dis")
                    streaming_movies = st.selectbox("Streaming movies", ["No internet service"], disabled=True, key="sp_sm_dis")
                else:
                    online_security = st.selectbox("Online security", ["No", "Yes"], key="sp_os")
                    online_backup = st.selectbox("Online backup", ["No", "Yes"], key="sp_ob")
                    device_protection = st.selectbox("Device protection", ["No", "Yes"], key="sp_dp")
                    tech_support = st.selectbox("Tech support", ["No", "Yes"], key="sp_ts")
                    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"], key="sp_tv")
                    streaming_movies = st.selectbox("Streaming movies", ["No", "Yes"], key="sp_sm")

        with c_acct:
            with st.container(border=True):
                st.subheader("Account information")
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="sp_contract")
                paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"], key="sp_paperless")
                payment_method = st.selectbox(
                    "Payment method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                    key="sp_payment",
                )
                monthly_charges = st.number_input(
                    "Monthly charges ($)",
                    min_value=0.0,
                    max_value=500.0,
                    value=75.0,
                    step=1.0,
                    format="%.2f",
                    key="sp_monthly",
                )
                total_charges = st.number_input(
                    "Total charges ($)",
                    min_value=0.0,
                    max_value=50000.0,
                    value=900.0,
                    step=10.0,
                    format="%.2f",
                    key="sp_total",
                )

        if st.button("Predict", type="primary", key="predict_single_btn", icon=":material/analytics:"):
            record = {
                "gender": gender,
                "SeniorCitizen": 1 if senior == "Yes" else 0,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": int(tenure),
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": float(monthly_charges),
                "TotalCharges": float(total_charges),
            }
            errors = validate_single_input(record, artifacts)
            if errors:
                st.error("\n".join(f"- {err}" for err in errors), title="Invalid input")
            else:
                X_single = preprocess_features(pd.DataFrame([record]), artifacts)
                res = predict_churn(model, X_single)
                label = res.labels[0]
                prob = float(res.probabilities[0]) if res.probabilities is not None else None
                st.session_state.prediction_history.append(label)
                st.session_state.single_prediction_result = {
                    "label": label,
                    "probability": prob,
                    "model_name": active_spec.display_name,
                }

        single_res = st.session_state.get("single_prediction_result")
        if single_res:
            with st.container(border=True):
                res_col1, res_col2 = st.columns(2, gap="medium")
                res_col1.metric("Prediction", single_res["label"], border=True, height="stretch")
                prob_text = (
                    f"{single_res['probability']:.1%}"
                    if single_res["probability"] is not None
                    else "Not supported"
                )
                res_col2.metric("Churn probability", prob_text, border=True, height="stretch")
                st.caption(f"Scored by {single_res['model_name']}")

if batch_tab.open:
    with batch_tab:
        uploaded = st.file_uploader("Upload customer CSV", type=["csv"], key="batch_csv_uploader")
        if uploaded is None:
            st.info("Upload a CSV file containing the required Telco customer columns.", icon=":material/upload_file:")
        else:
            raw_bytes = uploaded.getvalue()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
            try:
                raw_df = pd.read_csv(io.BytesIO(raw_bytes))
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}", title="CSV read error")
                st.stop()

            missing_cols, valid_df, invalid_df = validate_batch_dataframe(raw_df, artifacts)
            if missing_cols:
                st.error(
                    "Missing required columns: " + ", ".join(missing_cols),
                    title="Invalid CSV schema",
                )
                st.stop()

            st.subheader("Uploaded data preview")
            st.dataframe(
                raw_df.head(50),
                alt="Preview of the first 50 rows from the uploaded customer CSV file",
            )

            if not invalid_df.empty:
                st.warning(
                    f"{len(invalid_df):,} row(s) have missing or invalid values and were excluded without modifying inputs.",
                    icon=":material/warning:",
                )
                invalid_exp = st.expander(f"View {len(invalid_df):,} excluded row(s)", on_change="rerun")
                if invalid_exp.open:
                    with invalid_exp:
                        st.dataframe(invalid_df, alt="Rows excluded from batch prediction due to validation errors")

            if valid_df.empty:
                st.error("No valid rows remain to predict.", title="No valid rows")
                st.stop()

            batch_sig = f"{file_hash}_{active_key}"
            if st.button("Predict batch", type="primary", key="predict_batch_btn", icon=":material/play_arrow:"):
                X_batch = preprocess_features(valid_df, artifacts)
                batch_res = predict_churn(model, X_batch)

                out_df = valid_df.copy()
                out_df["Predicted_Churn"] = batch_res.labels
                if batch_res.supports_probability and batch_res.probabilities is not None:
                    out_df["Churn_Probability"] = [round(float(p), 4) for p in batch_res.probabilities]

                st.session_state.prediction_history.extend(batch_res.labels)
                st.session_state.batch_prediction_result = {
                    "signature": batch_sig,
                    "filename": uploaded.name,
                    "output_df": out_df,
                }

            saved_batch = st.session_state.get("batch_prediction_result")
            if saved_batch and saved_batch["signature"] == batch_sig:
                out_df = saved_batch["output_df"]
                st.subheader("Prediction results")
                st.dataframe(
                    out_df,
                    alt=f"Batch churn predictions for {len(out_df)} valid customer rows",
                )
                st.download_button(
                    label="Download predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"churn_predictions_{saved_batch['filename']}",
                    mime="text/csv",
                    type="primary",
                    icon=":material/download:",
                )
