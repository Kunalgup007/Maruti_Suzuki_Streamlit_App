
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

data = pd.read_csv(
    BASE / "deployment_sales.csv",
    parse_dates=["Date"]
)

ts = (
    data.set_index("Date")["Total_Sales"]
    .sort_index()
    .asfreq("MS")
    .astype(float)
)

if ts.isna().any():
    st.error("Historical data contains missing values.")
    st.stop()

with open(BASE / "model_config.json") as f:
    config = json.load(f)

# Available forecasting models

MODEL_NAMES = [
    "Seasonal Naive",
    "SARIMA",
    "SARIMA with Drift",
    "Growth-adjusted Seasonal Naive"
]

COLORS = {
    "Seasonal Naive": "#64748b",
    "SARIMA": "#2563eb",
    "SARIMA with Drift": "#16a34a",
    "Growth-adjusted Seasonal Naive": "#f59e0b"
}

# Calculate historical CAGR

def calculate_cagr(history):

    yearly = history.groupby(
        history.index.year
    ).sum()

    years = yearly.index[-1] - yearly.index[0]

    return (
        yearly.iloc[-1] / yearly.iloc[0]
    ) ** (1 / years) - 1

# Train statistical models

@st.cache_resource
def train_model(history, order, seasonal_order, drift):

    model = SARIMAX(
        history / 100000,
        order=order,
        seasonal_order=seasonal_order,
        trend="c" if drift else "n",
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

# Live forecasting function

def generate_prediction(history, year, models):

    forecast_end = pd.Timestamp(
        year=int(year),
        month=12,
        day=1
    )

    horizon = (
        (forecast_end.year - history.index[-1].year) * 12
        + forecast_end.month
        - history.index[-1].month
    )

    dates = pd.date_range(
        history.index[-1] + pd.offsets.MonthBegin(1),
        periods=horizon,
        freq="MS"
    )

    results = pd.DataFrame(index=dates)

    last_season = history.iloc[-12:].values

    for name in models:

        if name == "Seasonal Naive":

            results[name] = np.tile(
                last_season,
                int(np.ceil(horizon / 12))
            )[:horizon]

        elif name == "Growth-adjusted Seasonal Naive":

            growth = calculate_cagr(history)

            results[name] = [
                last_season[i % 12]
                * (1 + growth) ** (i // 12 + 1)
                for i in range(horizon)
            ]

        else:

            fitted = train_model(
                history,
                tuple(config["order"]),
                tuple(config["seasonal_order"]),
                name == "SARIMA with Drift"
            )

            prediction = fitted.get_forecast(
                steps=horizon
            )

            results[name] = (
                prediction.predicted_mean.values
                * 100000
            )

            intervals = (
                prediction.conf_int(alpha=0.05)
                * 100000
            )

            results[f"{name} Lower 95%"] = (
                intervals.iloc[:, 0].values
            )

            results[f"{name} Upper 95%"] = (
                intervals.iloc[:, 1].values
            )

    return results

# Application interface

st.title("🚘 Maruti Suzuki Sales Predictor")

st.caption(
    "Predictive Analytics | Interactive Forecasting System"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Historical Data",
    f"{len(ts)} months"
)

col2.metric(
    "2025 Annual Sales",
    f"{ts.loc['2025'].sum():,.0f}"
)

col3.metric(
    "Historical CAGR",
    f"{calculate_cagr(ts)*100:.2f}%"
)

st.divider()

# Prediction input

with st.form("forecast_form"):

    col1, col2 = st.columns(2)

    with col1:

        year = st.number_input(
            "Enter the year for prediction",
            min_value=2026,
            max_value=2030,
            value=2026,
            step=1
        )

    with col2:

        selected_model = st.selectbox(
            "Select forecasting model",
            [
                "Growth-adjusted Seasonal Naive",
                "SARIMA with Drift",
                "SARIMA",
                "Seasonal Naive",
                "Compare All Models"
            ]
        )

    submit = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )

# Execute live forecasting

if submit:

    models = (
        MODEL_NAMES
        if selected_model == "Compare All Models"
        else [selected_model]
    )

    try:

        with st.spinner("Calculating sales predictions..."):

            full_forecast = generate_prediction(
                ts,
                year,
                models
            )

            results = full_forecast[
                full_forecast.index.year == year
            ].copy()

            st.session_state["results"] = results
            st.session_state["year"] = year
            st.session_state["models"] = models
            st.session_state["full_forecast"] = full_forecast

    except Exception as e:

        st.error(f"Forecasting failed: {e}")
        st.stop()

# Display results

if "results" in st.session_state:

    results = st.session_state["results"]
    year = st.session_state["year"]
    models = st.session_state["models"]
    full_forecast = st.session_state["full_forecast"]

    st.header(f"Predicted Vehicle Sales for {year}")

    if year > 2027:

        st.warning(
            "Long-term projection beyond the evaluated "
            "24-month forecasting horizon. Interpret "
            "these results as planning scenarios."
        )

    for name in models:

        st.subheader(name)

        annual_sales = results[name].sum()

        previous_year = ts.loc["2025"].sum()

        growth = (
            (annual_sales / previous_year) - 1
        ) * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Annual Sales",
            f"{annual_sales:,.0f}"
        )

        c2.metric(
            "Average Monthly Sales",
            f"{results[name].mean():,.0f}"
        )

        c3.metric(
            "Growth vs 2025",
            f"{growth:.2f}%"
        )

    # Monthly forecast chart

    fig = go.Figure()

    for name in models:

        fig.add_trace(go.Scatter(
            x=results.index,
            y=results[name],
            mode="lines+markers",
            name=name,
            line=dict(
                color=COLORS[name],
                width=3
            )
        ))

    fig.update_layout(
        title=f"Monthly Sales Predictions – {year}",
        xaxis_title="Month",
        yaxis_title="Predicted Vehicles Sold",
        hovermode="x unified",
        height=450
    )

    fig.update_xaxes(tickformat="%b")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Annual projection chart

    st.subheader("Annual Sales Projection")

    annual_history = ts.groupby(ts.index.year).sum()

    annual_forecast = full_forecast[
        models
    ].groupby(full_forecast.index.year).sum()

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=annual_history.index,
        y=annual_history.values,
        mode="lines+markers",
        name="Actual Sales",
        line=dict(color="#64748b", width=3)
    ))

    for name in models:

        projection = pd.concat([
            annual_history.tail(1),
            annual_forecast[name]
        ])

        fig2.add_trace(go.Scatter(
            x=projection.index,
            y=projection.values,
            mode="lines+markers",
            name=name,
            line=dict(
                color=COLORS[name],
                dash="dash",
                width=3
            )
        ))

    fig2.update_layout(
        xaxis_title="Year",
        yaxis_title="Annual Vehicles Sold",
        height=450
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # Monthly results

    st.subheader("Monthly Prediction Table")

    table = results.round(0).copy()

    table.index = table.index.strftime("%B")

    st.dataframe(
        table,
        use_container_width=True
    )

    st.download_button(
        label="Download Predictions",
        data=results.round(0).to_csv(
            index_label="Date"
        ),
        file_name=f"Maruti_Suzuki_Forecast_{year}.csv",
        mime="text/csv"
    )

    st.caption(
        "SARIMA prediction bounds are nominal 95% "
        "model-based intervals. Negative lower bounds "
        "are statistical outputs, not feasible sales volumes."
    )

# Model evaluation

with st.expander("View Model Evaluation"):

    performance = pd.read_csv(
        BASE / "model_performance.csv"
    )

    st.dataframe(
        performance.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Original test winner: Seasonal Naive. "
        "Supplementary test winner: Growth-adjusted "
        "Seasonal Naive."
    )

st.divider()

st.caption(
    "Independent academic research project. Historical "
    "data cutoff: December 2025. Forecasts are statistical "
    "projections and not guaranteed future sales."
)
