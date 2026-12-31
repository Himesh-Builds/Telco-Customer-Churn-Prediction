"""Dashboard page showing real prediction counts and churn vs non-churn distribution."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

st.caption("Live summary of predictions recorded in the current session.")

history: list[str] = st.session_state.get("prediction_history", [])

if not history:
    st.info(
        "No predictions recorded yet. Run a single or batch prediction on the Prediction page to populate metrics.",
        icon=":material/info:",
    )
    st.stop()

total_predictions = len(history)
churn_count = sum(1 for label in history if label == "Churn")
non_churn_count = total_predictions - churn_count
churn_pct = (churn_count / total_predictions) * 100.0

col1, col2, col3, col4 = st.columns(4, gap="medium")
col1.metric("Total predictions", f"{total_predictions:,}", border=True, height="stretch")
col2.metric("Predicted churn", f"{churn_count:,}", border=True, height="stretch")
col3.metric("Predicted non-churn", f"{non_churn_count:,}", border=True, height="stretch")
col4.metric("Churn percentage", f"{churn_pct:.1f}%", border=True, height="stretch")

chart_df = pd.DataFrame(
    {
        "Outcome": ["Churn", "No Churn"],
        "Count": [churn_count, non_churn_count],
    }
)

fig = px.pie(
    chart_df,
    names="Outcome",
    values="Count",
    hole=0.58,
    color="Outcome",
    color_discrete_map={"Churn": "#DC2626", "No Churn": "#0D9488"},
)
fig.update_traces(textposition="inside", textinfo="percent+label")
fig.update_layout(
    margin=dict(t=24, b=16, l=16, r=16),
    height=340,
    paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
)

with st.container(border=True):
    st.subheader("Churn vs non-churn distribution")
    st.plotly_chart(
        fig,
        width="stretch",
        alt=(
            f"Prediction distribution: {churn_count} predicted churn ({churn_pct:.1f}%) "
            f"and {non_churn_count} predicted non-churn out of {total_predictions} total predictions."
        ),
    )
