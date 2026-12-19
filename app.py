
import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go

from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(
    page_title="Maruti Suzuki Sales Forecasting",
    page_icon="🚘",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# Load historical data

@st.cache_data
def load_data():
    sales = pd.read_csv(
        BASE / "deployment_sales.csv",
        parse_dates=["Date"]
    )

    return (
        sales.set_index("Date")["Total_Sales"]
        .sort_index()
        .asfreq("MS")
    )

sales = load_data()

if sales.isna().any():
    st.error("Historical data contains missing values.")
    st.stop()

with open(BASE / "model_config.json") as f:
    config = json.load(f)

performance = pd.read_csv(
    BASE / "model_performance.csv"
)

# Forecasting functions

@st.cache_data
def generate_forecasts(history, order, seasonal_order):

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
        raise RuntimeError("SARIMA failed to converge.")

    result = fitted.get_forecast(steps=24)

    intervals = result.conf_int(alpha=0.05) * 100000

    future_dates = pd.date_range(
        history.index[-1] + pd.offsets.MonthBegin(1),
        periods=24,
        freq="MS"
    )

    naive = np.tile(
        history.iloc[-12:].values,
        2
    )

    return pd.DataFrame({
        "Seasonal Naive": naive,
        "SARIMA": result.predicted_mean.values * 100000,
        "Lower 95%": intervals.iloc[:, 0].values,
        "Upper 95%": intervals.iloc[:, 1].values
    }, index=future_dates)

# Dashboard heading

st.title("🚘 Maruti Suzuki Sales Forecasting")
st.subheader("Predictive Analytics Dashboard")

st.caption(
    "MBA Research Project | Historical data: 2016–2025 | "
    "Forecast origin: December 2025"
)

# Sidebar controls

st.sidebar.header("Forecast Settings")

selected = st.sidebar.selectbox(
    "Select forecasting model",
    ["Both Models", "Seasonal Naive", "SARIMA"]
)

horizon = st.sidebar.slider(
    "Forecast horizon (months)",
    min_value=1,
    max_value=24,
    value=12
)

show_interval = st.sidebar.checkbox(
    "Show SARIMA prediction interval",
    value=True
)

try:
    forecasts = generate_forecasts(
        sales,
        tuple(config["order"]),
        tuple(config["seasonal_order"])
    ).iloc[:horizon]

except Exception as e:
    st.error(f"Forecast generation failed: {e}")
    st.stop()

models = (
    ["Seasonal Naive", "SARIMA"]
    if selected == "Both Models"
    else [selected]
)

# Key performance indicators

col1, col2, col3 = st.columns(3)

col1.metric(
    "Historical Observations",
    len(sales)
)

col2.metric(
    "2025 Actual Sales",
    f"{sales.loc['2025'].sum():,.0f}"
)

col3.metric(
    "Forecast Horizon",
    f"{horizon} months"
)

st.divider()

st.header("Sales Forecast")

metric_cols = st.columns(len(models))

for col, name in zip(metric_cols, models):
    col.metric(
        f"{name} Projected Sales",
        f"{forecasts[name].sum():,.0f}"
    )

# Interactive forecast visualisation

fig = go.Figure()

historical = sales.loc["2021":]

fig.add_trace(go.Scatter(
    x=historical.index,
    y=historical.values,
    name="Historical Sales",
    line=dict(color="#64748b", width=2)
))

colors = {
    "Seasonal Naive": "#f59e0b",
    "SARIMA": "#16a34a"
}

if "SARIMA" in models and show_interval:

    fig.add_trace(go.Scatter(
        x=forecasts.index,
        y=forecasts["Lower 95%"],
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=forecasts.index,
        y=forecasts["Upper 95%"],
        fill="tonexty",
        fillcolor="rgba(22,163,74,0.15)",
        line=dict(width=0),
        name="SARIMA 95% Prediction Interval"
    ))

for name in models:

    fig.add_trace(go.Scatter(
        x=forecasts.index,
        y=forecasts[name],
        mode="lines+markers",
        name=name,
        line=dict(
            color=colors[name],
            width=3,
            dash="dash"
        )
    ))

fig.update_layout(
    title="Historical and Forecasted Vehicle Sales",
    xaxis_title="Date",
    yaxis_title="Vehicles Sold",
    hovermode="x unified",
    height=500
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# Forecast table

st.header("Monthly Forecast Results")

columns = list(models)

if "SARIMA" in models and show_interval:
    columns += ["Lower 95%", "Upper 95%"]

forecast_table = forecasts[columns].round(0)

st.dataframe(
    forecast_table,
    use_container_width=True
)

st.download_button(
    "Download Forecast CSV",
    data=forecast_table.to_csv(index_label="Date"),
    file_name="maruti_sales_forecast.csv",
    mime="text/csv"
)

# Model evaluation results

st.divider()
st.header("Model Performance Evaluation")

st.dataframe(
    performance,
    use_container_width=True,
    hide_index=True
)

st.success(
    "Best model during validation: SARIMA"
)

st.info(
    "Best-performing model during testing: Seasonal Naive"
)

# Research limitations

st.header("Research Limitations")

st.warning(
    "Forecasts are based on historical observations "
    "through December 2025. They do not incorporate "
    "actual 2026 sales. Prediction intervals are "
    "model-based estimates and are not guaranteed."
)

st.caption(
    "Maruti Suzuki Sales Forecasting Using Predictive Analytics | "
    "Independent academic research project"
)
