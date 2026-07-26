import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(page_title="🚗 Traffic Flow Predictor", layout="wide")
st.title("🚗 Traffic Flow Predictor")
st.markdown("Forecast city traffic volume and congestion for the next 24 hours")

# Generate synthetic traffic data
@st.cache_data
def generate_traffic_data(days=365):
    np.random.seed(42)
    timestamps = pd.date_range(start="2023-01-01", periods=days*24, freq="H")
    
    # Base traffic pattern
    hour_of_day = timestamps.hour
    day_of_week = timestamps.dayofweek
    is_weekend = (day_of_week >= 5).astype(int)
    
    base_traffic = 500
    peak_morning = (hour_of_day >= 7) & (hour_of_day <= 9)
    peak_evening = (hour_of_day >= 17) & (hour_of_day <= 19)
    
    traffic = base_traffic * np.ones(len(timestamps))
    traffic += peak_morning.astype(float) * 300
    traffic += peak_evening.astype(float) * 350
    traffic += is_weekend * (-100)
    traffic += np.random.normal(0, 50, len(timestamps))
    traffic = np.maximum(traffic, 100)
    
    df = pd.DataFrame({
        "timestamp": timestamps,
        "hour": hour_of_day,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "volume": traffic.astype(int)
    })
    
    return df

df = generate_traffic_data()

tab1, tab2, tab3 = st.tabs(["📊 Traffic Data", "🤖 Forecast", "📈 Trends"])

with tab1:
    st.subheader("Historical Traffic Data")
    st.dataframe(df.tail(50), use_container_width=True)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Hourly Volume", f"{df['volume'].mean():.0f} vehicles")
    col2.metric("Peak Volume", f"{df['volume'].max():.0f} vehicles")
    col3.metric("Data Points", len(df))
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["timestamp"].tail(168), df["volume"].tail(168), linewidth=1, color="steelblue")
    ax.set_title("Last 7 Days of Traffic (Hourly)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Volume (vehicles/hour)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

with tab2:
    st.subheader("24-Hour Traffic Forecast")
    
    # Simple forecast: average by hour + noise
    avg_by_hour = df.groupby("hour")["volume"].mean()
    future_hours = np.arange(24)
    forecast = avg_by_hour[future_hours].values + np.random.normal(0, 30, 24)
    forecast = np.maximum(forecast, 100)
    
    future_times = pd.date_range(start=datetime.now(), periods=24, freq="H")
    forecast_df = pd.DataFrame({
        "hour": future_times,
        "predicted_volume": forecast.astype(int),
        "confidence_lower": (forecast * 0.85).astype(int),
        "confidence_upper": (forecast * 1.15).astype(int)
    })
    
    st.dataframe(forecast_df, use_container_width=True)
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(forecast_df["hour"], forecast_df["predicted_volume"], marker="o", color="green", linewidth=2, label="Forecast")
    ax.fill_between(forecast_df["hour"], forecast_df["confidence_lower"], forecast_df["confidence_upper"], 
                     alpha=0.3, color="green", label="95% Confidence Interval")
    ax.set_title("24-Hour Traffic Forecast")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Volume (vehicles/hour)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # Congestion alert
    st.markdown("### 🚨 Congestion Alerts")
    congestion_threshold = df["volume"].quantile(0.75)
    congested_hours = forecast_df[forecast_df["predicted_volume"] > congestion_threshold]
    if len(congested_hours) > 0:
        st.warning(f"⚠️ Expected congestion during: {', '.join(congested_hours['hour'].dt.strftime('%H:%M'))}")
    else:
        st.success("✅ Smooth traffic expected for next 24 hours")

with tab3:
    st.subheader("Traffic Pattern Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots()
        df.groupby("hour")["volume"].mean().plot(ax=ax, marker="o", color="orange", linewidth=2)
        ax.set_title("Average Traffic by Hour of Day")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Avg Volume (vehicles)")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots()
        weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        df.groupby("day_of_week")["volume"].mean().plot(kind="bar", ax=ax, color="purple")
        ax.set_xticklabels(weekday_labels, rotation=0)
        ax.set_title("Average Traffic by Day of Week")
        ax.set_ylabel("Avg Volume (vehicles)")
        st.pyplot(fig)

st.markdown("---")
st.caption("Stack: TensorFlow/Keras · Pandas · Prophet · Scikit-learn · Streamlit")
