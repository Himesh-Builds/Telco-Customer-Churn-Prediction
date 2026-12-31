"""Model Information page showing benchmark metrics and active model selector."""

from __future__ import annotations

import streamlit as st

from utils.prediction import DEFAULT_MODEL_KEY, MODEL_REGISTRY

st.caption("Held-out test set evaluation metrics and active classifier selection.")

model_keys = list(MODEL_REGISTRY.keys())
current_key = st.session_state.get("selected_model_key", DEFAULT_MODEL_KEY)

if st.session_state.get("info_model_select") != current_key:
    st.session_state.info_model_select = current_key


def _sync_from_info() -> None:
    chosen = st.session_state.get("info_model_select")
    if chosen in MODEL_REGISTRY:
        st.session_state.selected_model_key = chosen
    else:
        st.session_state.info_model_select = st.session_state.selected_model_key


st.segmented_control(
    "Active prediction model",
    options=model_keys,
    format_func=lambda k: MODEL_REGISTRY[k].display_name,
    selection_mode="single",
    key="info_model_select",
    on_change=_sync_from_info,
)

cols = st.columns(2, gap="medium")
for col, key in zip(cols, model_keys):
    spec = MODEL_REGISTRY[key]
    is_active = key == st.session_state.get("selected_model_key", DEFAULT_MODEL_KEY)
    with col:
        with st.container(border=True):
            status = "Active" if is_active else "Available"
            st.subheader(spec.display_name)
            st.caption(f"Status: {status}")
            m1, m2 = st.columns(2, gap="small")
            m1.metric("Accuracy", f"{spec.accuracy_pct:.2f}%", border=True, height="stretch")
            m2.metric("Precision", f"{spec.precision:.2f}", border=True, height="stretch")
            m3, m4 = st.columns(2, gap="small")
            m3.metric("Recall", f"{spec.recall:.2f}", border=True, height="stretch")
            m4.metric("F1-score", f"{spec.f1:.2f}", border=True, height="stretch")

st.info(
    "These metrics come from the held-out test set evaluation and are not guarantees of future prediction performance.",
    icon=":material/info:",
)
