"""ChurnGuard – Customer Churn Intelligence Streamlit Entrypoint."""

from __future__ import annotations

import streamlit as st

from utils.prediction import DEFAULT_MODEL_KEY, MODEL_REGISTRY

st.set_page_config(layout="wide", initial_sidebar_state="expanded")

if "selected_model_key" not in st.session_state:
    st.session_state.selected_model_key = DEFAULT_MODEL_KEY
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


def _sync_sidebar_model() -> None:
    st.session_state.selected_model_key = st.session_state.sidebar_model_select


with st.sidebar:
    st.markdown("### ChurnGuard")
    st.caption("Customer Churn Intelligence")
    st.divider()

    model_keys = list(MODEL_REGISTRY.keys())
    if st.session_state.get("sidebar_model_select") != st.session_state.selected_model_key:
        st.session_state.sidebar_model_select = st.session_state.selected_model_key

    st.selectbox(
        "Active model",
        options=model_keys,
        format_func=lambda k: MODEL_REGISTRY[k].display_name,
        key="sidebar_model_select",
        on_change=_sync_sidebar_model,
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/1_dashboard.py",
            title="Dashboard",
            icon=":material/dashboard:",
            default=True,
            help="Summary metrics and churn distribution from recorded predictions.",
        ),
        st.Page(
            "app_pages/2_prediction.py",
            title="Prediction",
            icon=":material/analytics:",
            help="Run single customer predictions or score an uploaded CSV batch.",
        ),
        st.Page(
            "app_pages/3_model_information.py",
            title="Model Information",
            icon=":material/model_training:",
            help="Compare benchmark metrics for the trained models and switch active model.",
        ),
    ],
    position="sidebar",
)

st.title(page.title, icon=page.icon)
page.run()
