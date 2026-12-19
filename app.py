
import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go

from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(
    page_title="Maruti Suzuki Sales Predictor",
    page_icon="🚘",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# Load historical training data

sales = pd.read_csv(
    BASE / "deployment_sales.csv",
    parse_dates=["Date"]
)

ts = (
    sales.set_index("Date")["Total_Sales"]
    .sort_index()
    .asfreq("MS")
    .astype(float)
)

if ts.isna().any():
    st.error("Missing values in historical data.")
    st.stop()

with open(BASE / "model_config.json") as f:
    config = json.load(f)

# Application heading

st.title("🚘 Maruti Suzuki Sales Predictor")

st.caption(
    "Predictive Analytics | MBA Research Project"
)

st.info(
    f"Training data: {ts.index[0]:%B %Y} "
    f"to {ts.index[-1]:%B %Y}"
)

# User input form

first_year = ts.index[-1].year + 1

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        prediction_year = st.number_input(
            "Enter prediction year",
            min_value=first_year,
            max_value=first_year + 4,
            value=first_year,
            step=1
        )

    with col2:

        selected_model = st.selectbox(
            "Select forecasting model",
            [
                "SARIMA",
                "Seasonal Naive",
                "Both Models"
            ]
        )

    predict_button = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )

# Train SARIMA model

@st.cache_resource
def train_sarima(history, order, seasonal_order):

    model = SARIMAX(
        history / 100000,
        order=order,
        seasonal_order=seasonal_order,
        trend="c" if order[1] + seasonal_order[1] == 0 else "n",
        enforce_stationarity=True,
        enforce_invertibility=True
    )

    fitted = model.fit(
        disp=False,
        maxiter=200
    )

    if not fitted.mle_retvals.get("converged", False):
        raise RuntimeError("Model did not converge.")

    return fitted

# Generate new predictions

if predict_button:

    try:

        with st.spinner("Generating sales predictions..."):

            forecast_end = pd.Timestamp(
                year=int(prediction_year),
                month=12,
                day=1
            )

            horizon = (
                (forecast_end.year - ts.index[-1].year) * 12
                + forecast_end.month
                - ts.index[-1].month
            )

            future_dates = pd.date_range(
                ts.index[-1] + pd.offsets.MonthBegin(1),
                periods=horizon,
                freq="MS"
            )

            predictions = pd.DataFrame(
                index=future_dates
            )

            # Live Seasonal Naive predictions

            if selected_model in [
                "Seasonal Naive",
                "Both Models"
            ]:

                predictions["Seasonal Naive"] = np.tile(
                    ts.iloc[-12:].values,
                    int(np.ceil(horizon / 12))
                )[:horizon]

            # Live SARIMA predictions

            if selected_model in [
                "SARIMA",
                "Both Models"
            ]:

                fitted = train_sarima(
                    ts,
                    tuple(config["order"]),
                    tuple(config["seasonal_order"])
                )

                result = fitted.get_forecast(
                    steps=horizon
                )

                predictions["SARIMA"] = (
                    result.predicted_mean.values
                    * 100000
                )

                intervals = (
                    result.conf_int(alpha=0.05)
                    * 100000
                )

                predictions["Lower 95%"] = (
                    intervals.iloc[:, 0].values
                )

                predictions["Upper 95%"] = (
                    intervals.iloc[:, 1].values
                )

            # Extract selected prediction year

            annual_prediction = predictions[
                predictions.index.year == prediction_year
            ].copy()

            st.session_state["prediction"] = (
                annual_prediction
            )

            st.session_state["year"] = prediction_year

            st.session_state["model"] = selected_model

    except Exception as e:

        st.error(f"Prediction failed: {e}")
        st.stop()

# Display generated predictions

if "prediction" in st.session_state:

    results = st.session_state["prediction"]
    year = st.session_state["year"]

    models = [
        name for name in ["SARIMA", "Seasonal Naive"]
        if name in results.columns
    ]

    st.divider()

    st.header(f"Sales Prediction for {year}")

    if year > 2027:

        st.warning(
            "This forecast extends beyond the original "
            "24-month evaluated horizon. Long-term "
            "predictions involve substantial uncertainty."
        )

    for name in models:

        st.subheader(name)

        annual_total = results[name].sum()
        monthly_average = results[name].mean()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Annual Sales",
            f"{annual_total:,.0f}"
        )

        col2.metric(
            "Average Monthly Sales",
            f"{monthly_average:,.0f}"
        )

        col3.metric(
            "Highest Sales Month",
            results[name].idxmax().strftime("%B")
        )

    # Monthly forecast graph

    fig = go.Figure()

    if "SARIMA" in models:

        fig.add_trace(go.Scatter(
            x=results.index,
            y=results["Lower 95%"],
            line=dict(width=0),
            showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=results.index,
            y=results["Upper 95%"],
            fill="tonexty",
            fillcolor="rgba(22,163,74,0.15)",
            line=dict(width=0),
            name="SARIMA 95% Prediction Interval"
        ))

    for name in models:

        fig.add_trace(go.Scatter(
            x=results.index,
            y=results[name],
            mode="lines+markers",
            name=name,
            line=dict(width=3)
        ))

    fig.update_layout(
        title=f"Monthly Sales Predictions – {year}",
        xaxis_title="Month",
        yaxis_title="Predicted Vehicles Sold",
        hovermode="x unified",
        height=450
    )

    fig.update_xaxes(
        tickformat="%b"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Monthly prediction table

    st.subheader("Monthly Prediction Results")

    table = results.round(0).copy()

    table.index = table.index.strftime("%B")

    st.dataframe(
        table,
        use_container_width=True
    )

    # Download generated predictions

    st.download_button(
        label="Download Prediction CSV",
        data=results.round(0).to_csv(
            index_label="Date"
        ),
        file_name=f"Maruti_Suzuki_Prediction_{year}.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Academic research application. Predictions are "
    "statistical estimates based on historical data "
    "through December 2025, not guaranteed sales figures."
)
