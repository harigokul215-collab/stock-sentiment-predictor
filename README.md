# 📈 MarketMood Pro

MarketMood Pro is a beginner-friendly Streamlit web app that combines live stock fundamentals, news sentiment analysis (via NLTK VADER and Finnhub), and a machine learning classifier (Logistic Regression) to estimate next-day stock movement probability.

## Key Fixes & Features Added

1. **Feature Inference Fix**: Fixed the time-series target alignment bug where the latest day's feature vector was dropped during `dropna()`. Predictions are now properly computed for tomorrow's unseen price movement.
2. **Dynamic API Key Entry**: Users can input a free Finnhub API Key via the sidebar or rely on automatic sample headline fallback mode.
3. **Flexible Charting**: Integrated Plotly candlestick charts alongside traditional line plots with multi-range period selection (`1mo`, `6mo`, `1y`, `2y`, `5y`).
4. **Resilient yfinance Fetching**: Replaced multi-index column dependencies with `yf.Ticker().history()` for zero-breakage data loading.

## Setup Instructions

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
