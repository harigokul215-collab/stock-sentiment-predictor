from datetime import date, timedelta
import nltk
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Configuration & Constants
# -----------------------------
SUPPORTED_TICKERS = ["AAPL", "MSFT", "TSLA", "NVDA"]

COMPANY_DESCRIPTIONS = {
    "AAPL": "Apple designs iPhones, Macs, iPads, wearables, and digital services used by consumers worldwide.",
    "MSFT": "Microsoft builds software, cloud services, AI tools, gaming products, and enterprise technology solutions.",
    "TSLA": "Tesla makes electric vehicles, battery storage systems, solar products, and energy technology.",
    "NVDA": "Nvidia designs GPUs, AI chips, and accelerated computing platforms used in gaming, data centers, and AI.",
}

FALLBACK_HEADLINES = {
    "AAPL": [
        "Apple shares rise as services revenue remains strong",
        "Apple faces pressure from slower iPhone demand",
        "Analysts expect Apple to announce new AI features",
        "Apple supplier reports stable premium device orders",
        "Apple stock slips as regulatory concerns remain in focus",
    ],
    "MSFT": [
        "Microsoft cloud revenue grows as AI demand improves",
        "Microsoft expands Copilot features for business users",
        "Analysts remain positive on Microsoft enterprise demand",
        "Microsoft invests heavily in data center capacity",
        "Microsoft shares hold steady before earnings",
    ],
    "TSLA": [
        "Tesla shares fall as price cuts pressure margins",
        "Tesla delivery growth disappoints some investors",
        "Tesla announces progress on lower-cost vehicle plans",
        "Tesla energy storage demand remains strong",
        "Tesla faces rising competition in electric vehicles",
    ],
    "NVDA": [
        "Nvidia gains as AI chip demand remains strong",
        "Nvidia analysts raise targets after data center strength",
        "Nvidia stock slips as valuation concerns increase",
        "Nvidia announces new AI computing platform",
        "Nvidia partners expand capacity for AI servers",
    ],
}

RANGE_OPTIONS = {
    "1 month": "1mo",
    "6 months": "6mo",
    "1 year": "1y",
    "2 years": "2y",
    "5 years": "5y",
}

# -----------------------------
# Formatting Helpers
# -----------------------------
def show_value(value, value_type="text"):
    if value is None or value == "" or value == "None":
        return "N/A"
    try:
        if pd.isna(value):
            return "N/A"
    except Exception:
        pass

    if value_type == "money":
        try:
            return f"${float(value):,.2f}"
        except Exception:
            return "N/A"

    if value_type == "large_number":
        try:
            val = float(value)
            if val >= 1_000_000_000_000:
                return f"${val / 1_000_000_000_000:.2f}T"
            if val >= 1_000_000_000:
                return f"${val / 1_000_000_000:.2f}B"
            if val >= 1_000_000:
                return f"${val / 1_000_000:.2f}M"
            return f"${val:,.0f}"
        except Exception:
            return "N/A"

    if value_type == "number":
        try:
            return f"{float(value):,.2f}"
        except Exception:
            return "N/A"

    if value_type == "integer":
        try:
            return f"{int(value):,}"
        except Exception:
            return "N/A"

    if value_type == "percent":
        try:
            return f"{float(value) * 100:.2f}%"
        except Exception:
            return "N/A"

    return str(value)

def make_range(low, high):
    low_text = show_value(low, "money")
    high_text = show_value(high, "money")
    if low_text == "N/A" or high_text == "N/A":
        return "N/A"
    return f"{low_text} - {high_text}"

# -----------------------------
# Cached Helper Functions
# -----------------------------
@st.cache_resource
def get_sentiment_analyzer():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()

@st.cache_data(ttl=3600)
def fetch_company_info(ticker):
    try:
        t = yf.Ticker(ticker)
        info = t.info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}

@st.cache_data(ttl=3600)
def fetch_stock_prices(ticker, period="6mo"):
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval="1d")
        if df.empty:
            return pd.DataFrame()
        
        df = df.reset_index()
        df.columns = [str(col).lower() for col in df.columns]
        
        if "date" not in df.columns or "close" not in df.columns:
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        required_cols = ["date", "open", "high", "low", "close", "volume"]
        available_cols = [c for c in required_cols if c in df.columns]
        
        return df[available_cols].dropna().reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=3600)
def fetch_news(ticker, api_key=""):
    today = date.today()
    start_date = today - timedelta(days=14)

    if not api_key or api_key == "YOUR_KEY_HERE":
        return make_fallback_news(
            ticker,
            "Showing sample headlines because no Finnhub API key was provided.",
        )

    url = "https://finnhub.io/api/v1/company-news"
    params = {
        "symbol": ticker,
        "from": start_date.isoformat(),
        "to": today.isoformat(),
        "token": api_key,
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        news_items = response.json()

        rows = []
        for item in news_items[:20]:
            headline = item.get("headline")
            published_time = item.get("datetime")
            if headline:
                pub_date = pd.to_datetime(published_time, unit="s").date() if published_time else today
                rows.append({
                    "date": pub_date,
                    "source": item.get("source", "Finnhub"),
                    "headline": headline,
                })

        if not rows:
            return make_fallback_news(
                ticker,
                "No live headlines found on Finnhub; showing sample headlines instead.",
            )

        return pd.DataFrame(rows), "Live headlines loaded successfully via Finnhub API."
    except Exception as e:
        return make_fallback_news(
            ticker,
            f"Unable to fetch live news ({str(e)}); showing sample headlines instead.",
        )

def make_fallback_news(ticker, message):
    today = date.today()
    headlines = FALLBACK_HEADLINES.get(ticker, FALLBACK_HEADLINES["AAPL"])
    rows = []
    for i, headline in enumerate(headlines):
        rows.append({
            "date": today - timedelta(days=i),
            "source": "Sample",
            "headline": headline,
        })
    return pd.DataFrame(rows), message

def score_sentiment(news_df):
    if news_df.empty or "headline" not in news_df.columns:
        return pd.DataFrame()

    analyzer = get_sentiment_analyzer()
    scored = news_df.copy()

    scored["sentiment"] = scored["headline"].apply(
        lambda text: analyzer.polarity_scores(str(text))["compound"]
    )

    scored["sentiment_label"] = pd.cut(
        scored["sentiment"],
        bins=[-1.01, -0.05, 0.05, 1.01],
        labels=["Negative", "Neutral", "Positive"],
    )

    return scored

# -----------------------------
# Machine Learning Pipeline
# -----------------------------
def build_model_data(price_df, avg_sentiment):
    if price_df.empty or len(price_df) < 30:
        return pd.DataFrame(), None

    data = price_df.copy()
    data["return_1d"] = data["close"].pct_change()
    data["volume_change"] = data["volume"].pct_change()
    data["sentiment"] = avg_sentiment
    data["next_close"] = data["close"].shift(-1)
    data["target_up"] = (data["next_close"] > data["close"]).astype(int)

    # Clean rows with complete feature data
    data = data.dropna(subset=["return_1d", "volume_change"]).reset_index(drop=True)

    # Latest row (unseen future target) for inference
    latest_feature_row = data.iloc[[-1]][["sentiment", "return_1d", "volume_change"]]

    # Training set drops the last row because its next_close target is unknown (tomorrow)
    train_data = data.dropna(subset=["target_up"]).reset_index(drop=True)

    return train_data, latest_feature_row

def train_models(model_df, latest_feature_row):
    if model_df.empty or len(model_df) < 25:
        return None, None, None

    if model_df["target_up"].nunique() < 2:
        return None, None, None

    features = ["sentiment", "return_1d", "volume_change"]
    X = model_df[features]
    y = model_df["target_up"]

    split_index = int(len(model_df) * 0.75)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    if len(X_train) < 10 or len(X_test) < 5 or y_train.nunique() < 2:
        return None, None, None

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    logistic = LogisticRegression()
    logistic.fit(X_train, y_train)
    logistic_pred = logistic.predict(X_test)

    comparison = pd.DataFrame({
        "Model": ["Simple Baseline", "Logistic Regression"],
        "Accuracy": [
            accuracy_score(y_test, baseline_pred),
            accuracy_score(y_test, logistic_pred),
        ],
    })

    probability_up = logistic.predict_proba(latest_feature_row)[0][1]

    return logistic, comparison, probability_up

def get_prediction_from_current_data(ticker, avg_sentiment):
    prices = fetch_stock_prices(ticker, period="6mo")
    if prices.empty:
        return None, None, "Price data is unavailable."

    model_df, latest_features = build_model_data(prices, avg_sentiment)
    if model_df.empty or len(model_df) < 25:
        return None, None, "Not enough data to train the model."

    model, comparison, probability_up = train_models(model_df, latest_features)
    if model is None:
        return None, None, "Model could not be trained safely with available data."

    return probability_up, comparison, "Prediction ready."

# -----------------------------
# Streamlit Layout & Routing
# -----------------------------
st.set_page_config(page_title="MarketMood Pro", layout="wide", page_icon="📈")

# Sidebar Configuration
st.sidebar.title("📈 MarketMood Pro")
st.sidebar.caption("AI-Powered Sentiment & Stock Predictor")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "News & Sentiment", "Model Insights"],
)

ticker = st.sidebar.selectbox("Choose a Ticker", SUPPORTED_TICKERS)

finnhub_key = st.sidebar.text_input(
    "Finnhub API Key (Optional)",
    type="password",
    help="Enter a free API key from finnhub.io to load live news."
)

st.title("📈 MarketMood Pro")
st.write("Analyze stock fundamentals, current news sentiment, and AI next-day direction probability.")

# PAGE 1: HOME
if page == "Home":
    st.header(f"{ticker} Overview")
    st.markdown(f"**Company Profile:** {COMPANY_DESCRIPTIONS[ticker]}")

    st.subheader("Key Financial Metrics")
    with st.spinner("Fetching financial metrics from yfinance..."):
        info = fetch_company_info(ticker)

    company_name = info.get("longName") or info.get("shortName") or ticker
    sector = info.get("sector")
    industry = info.get("industry")
    current_price = info.get("currentPrice") or info.get("regularMarketPrice")
    previous_close = info.get("previousClose")
    open_price = info.get("open")
    day_range = make_range(info.get("dayLow"), info.get("dayHigh"))
    year_range = make_range(info.get("fiftyTwoWeekLow"), info.get("fiftyTwoWeekHigh"))
    volume = info.get("volume")
    average_volume = info.get("averageVolume")
    market_cap = info.get("marketCap")
    pe_ratio = info.get("trailingPE")
    eps = info.get("trailingEps")
    dividend_yield = info.get("dividendYield")
    beta = info.get("beta")
    target_estimate = info.get("targetMeanPrice")

    details = pd.DataFrame({
        "Metric": [
            "Company Name", "Sector", "Industry", "Current Price",
            "Previous Close", "Open", "Day Range", "52 Week Range",
            "Volume", "Average Volume", "Market Cap", "PE Ratio",
            "EPS", "Dividend Yield", "Beta", "1Y Target Estimate"
        ],
        "Value": [
            show_value(company_name), show_value(sector), show_value(industry),
            show_value(current_price, "money"), show_value(previous_close, "money"),
            show_value(open_price, "money"), day_range, year_range,
            show_value(volume, "integer"), show_value(average_volume, "integer"),
            show_value(market_cap, "large_number"), show_value(pe_ratio, "number"),
            show_value(eps, "number"), show_value(dividend_yield, "percent"),
            show_value(beta, "number"), show_value(target_estimate, "money")
        ]
    })

    st.dataframe(details, use_container_width=True, hide_index=True)

    st.subheader("Interactive Price Chart")
    col_range, col_style = st.columns([2, 1])
    with col_range:
        selected_range = st.selectbox(
            "Select Timeframe",
            list(RANGE_OPTIONS.keys()),
            index=1
        )
    with col_style:
        chart_style = st.selectbox("Chart Style", ["Line Chart", "Candlestick Chart"])

    prices = fetch_stock_prices(ticker, period=RANGE_OPTIONS[selected_range])

    if prices.empty:
        st.error("No stock price data available right now.")
    else:
        latest_close = prices["close"].iloc[-1]
        first_close = prices["close"].iloc[0]
        period_return = ((latest_close / first_close) - 1) * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("Latest Close", show_value(latest_close, "money"))
        col2.metric("Start Period Close", show_value(first_close, "money"))
        col3.metric("Period Return", f"{period_return:+.2f}%")

        if chart_style == "Line Chart":
            fig = px.line(
                prices, x="date", y="close",
                title=f"{ticker} Closing Price ({selected_range})",
                labels={"date": "Date", "close": "Closing Price ($)"}
            )
        else:
            fig = go.Figure(data=[go.Candlestick(
                x=prices['date'],
                open=prices['open'],
                high=prices['high'],
                low=prices['low'],
                close=prices['close']
            )])
            fig.update_layout(title=f"{ticker} Candlestick Chart ({selected_range})", xaxis_title="Date", yaxis_title="Price ($)")

        st.plotly_chart(fig, use_container_width=True)

        st.write("Recent Historical Prices")
        clean_table = prices.copy()
        clean_table["date"] = clean_table["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(clean_table.tail(15), use_container_width=True, hide_index=True)

# PAGE 2: NEWS & SENTIMENT
elif page == "News & Sentiment":
    st.header(f"News & Sentiment Analysis for {ticker}")

    news_df, news_message = fetch_news(ticker, api_key=finnhub_key)
    scored_news = score_sentiment(news_df)

    st.info(news_message)

    if scored_news.empty:
        st.error("No headlines available.")
    else:
        st.subheader("Recent Market Headlines")
        st.dataframe(
            scored_news[["date", "source", "headline", "sentiment", "sentiment_label"]],
            use_container_width=True,
            hide_index=True
        )

        avg_sentiment = scored_news["sentiment"].mean()
        positive_count = (scored_news["sentiment"] > 0.05).sum()
        negative_count = (scored_news["sentiment"] < -0.05).sum()
        neutral_count = len(scored_news) - (positive_count + negative_count)

        st.subheader("Sentiment Summary Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Average Sentiment", f"{avg_sentiment:+.3f}")
        col2.metric("Positive Headlines", int(positive_count))
        col3.metric("Neutral Headlines", int(neutral_count))
        col4.metric("Negative Headlines", int(negative_count))

        sentiment_fig = px.histogram(
            scored_news,
            x="sentiment",
            color="sentiment_label",
            title="Headline Sentiment Score Distribution",
            labels={"sentiment": "Sentiment Score (-1 to +1)", "sentiment_label": "Category"}
        )
        st.plotly_chart(sentiment_fig, use_container_width=True)

        probability_up, comparison, prediction_message = get_prediction_from_current_data(ticker, avg_sentiment)

        st.subheader("AI Next-Day Sentiment Forecast")
        if probability_up is None:
            st.warning("Insufficient data to compute next-day probability.")
        else:
            prob_down = 1 - probability_up
            if probability_up >= 0.50:
                st.success(f"🤖 **Model Direction:** Estimated **{probability_up:.1%}** chance of an UPWARD price move tomorrow.")
            else:
                st.error(f"🤖 **Model Direction:** Estimated **{prob_down:.1%}** chance of a DOWNWARD price move tomorrow.")

# PAGE 3: MODEL INSIGHTS
elif page == "Model Insights":
    st.header(f"Predictive Model Diagnostics for {ticker}")

    news_df, news_message = fetch_news(ticker, api_key=finnhub_key)
    scored_news = score_sentiment(news_df)

    if scored_news.empty:
        st.error("No headline data available to compute sentiment features.")
        st.stop()

    avg_sentiment = scored_news["sentiment"].mean()
    prices = fetch_stock_prices(ticker, period="6mo")

    if prices.empty:
        st.error("Unable to download stock history for training.")
        st.stop()

    model_df, latest_features = build_model_data(prices, avg_sentiment)

    if model_df.empty or len(model_df) < 25:
        st.error("Insufficient historic trading records for model evaluation.")
        st.stop()

    model, comparison, probability_up = train_models(model_df, latest_features)

    if model is None or comparison is None or probability_up is None:
        st.error("Could not train Logistic Regression safely.")
        st.stop()

    prob_down = 1 - probability_up

    st.subheader("Probability Breakdown")
    col1, col2 = st.columns(2)
    col1.metric("Chance of Moving UP", f"{probability_up:.1%}")
    col2.metric("Chance of Moving DOWN", f"{prob_down:.1%}")

    if probability_up > 0.55:
        st.success("The model indicates positive upward momentum.")
    elif probability_up < 0.45:
        st.error("The model indicates negative downward pressure.")
    else:
        st.info("The model is currently neutral / uncertain.")

    st.subheader("Model Benchmark vs Simple Baseline")
    readable_comparison = comparison.copy()
    readable_comparison["Accuracy"] = readable_comparison["Accuracy"].apply(lambda x: f"{x:.1%}")
    st.dataframe(readable_comparison, use_container_width=True, hide_index=True)

    st.subheader("Historical Next-Day Up/Down Distribution")
    movement_counts = model_df["target_up"].map({1: "Up Days", 0: "Down Days"}).value_counts().reset_index()
    movement_counts.columns = ["Movement", "Count"]

    movement_fig = px.bar(
        movement_counts,
        x="Movement",
        y="Count",
        title="Training Set Directional Balance",
        labels={"Movement": "Direction", "Count": "Trading Days"}
    )
    st.plotly_chart(movement_fig, use_container_width=True)
