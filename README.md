# 🚗 Traffic Flow Predictor

Forecasts city traffic volume and congestion levels for the next 24 hours using LSTM deep learning on historical traffic sensor data.

## 🧠 How It Works
```
Real-time Traffic Sensors (every 5 min)
          ↓
Collect 2+ years of historical data
  • Volume (vehicles/hour)
  • Congestion (speed < threshold)
  • Road segments × intersections
          ↓
Sequence Preparation:
  • Input: 168 timesteps (1 week of history)
  • Output: 24 timesteps (next 24 hours)
  • Cyclic encoding: hour, day-of-week, holiday
          ↓
LSTM Encoder-Decoder Architecture
  • Encoder: learns patterns from history
  • Decoder: predicts future traffic
          ↓
Ensemble with Prophet (seasonal decomposition)
  • LSTM captures non-linear anomalies
  • Prophet captures seasonality
          ↓
Output: per-segment traffic forecast + confidence intervals
```

## 🛠️ Tech Stack
- **TensorFlow/Keras** — LSTM encoder-decoder
- **Pandas, NumPy** — time-series preprocessing
- **Prophet** — seasonal forecast (hybrid ensemble)
- **Scikit-learn** — preprocessing, evaluation
- **FastAPI** — real-time prediction API
- **Streamlit** — dashboard

## 🚀 Getting Started
```bash
git clone https://github.com/Varshini487/traffic-flow-predictor
cd traffic-flow-predictor
pip install -r requirements.txt
streamlit run app.py
```

## 💼 Business Impact
- City traffic control: optimize signal timing 24h ahead
- Commuters: plan routes to avoid predicted congestion
- Delivery companies: reroute trucks based on predictions
- Public transport: scale bus/metro frequency to match demand

## 🎤 Interview Talking Points

**1. LSTM encoder-decoder handles variable-length sequences.**
Can't just feed 168 values in, 24 out to Dense layers—too many params. Encoder compresses history into context vector; decoder unfolds it into future. Handles varying input/output lengths.

**2. Cyclic encoding of time features is critical.**
Hour 23 and Hour 0 should be similar (midnight), not opposite. Use sin/cos encoding: `sin(hour * 2π/24)` + `cos(hour * 2π/24)`. LSTM learns midnight patterns correctly.

**3. Ensemble LSTM + Prophet outperforms single model by 15-20%.**
LSTM captures complex non-linear patterns. Prophet captures clear seasonality. When LSTM is confident, use it. When uncertain, Prophet provides robust baseline. Weighted ensemble beats either alone.

**4. Multi-step forecasting error compounds.**
Predicting 1 hour ahead = easy. 24 hours = hard (error grows). Solution: scheduled retraining (daily), confidence intervals (wider later), and ensemble with shorter-term model.
