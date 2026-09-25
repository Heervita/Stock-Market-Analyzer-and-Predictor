# importing libraries 
import streamlit as st
import pandas as pd
import numpy as np
from keras.models import load_model
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from utils import compute_rsi, compute_macd, compute_bollinger_bands, normalize_series, generate_csv_download

@st.cache_data  # The data is cached and not re-downloaded unless the inputs change
def fetch_stock_data(ticker, start_date, end_date):
    try:
        stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if stock_data.empty:
            st.error("No data found for the given ticker or date range.") # Checks is the data founded. If not,shows an ERROR and exits
            return None
        # Flatten MultiIndex columns from newer yfinance versions
        # e.g., (Close, GOOG) becomes just Close
        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = stock_data.columns.get_level_values(0)
        return stock_data
    except Exception as e:   # Handels any download errors
        st.error(f"Error fetching data: {str(e)}")
        return None

def prepare_prediction_data(stock_data, scaler, lookback=100):  # Prepares the stock data to feed the ML model
    x_test = stock_data[['Close']].values  # Takes the "Close" coloumn of the stock data
    scaled_data = scaler.fit_transform(x_test)  # scales closing price into range of 0 to 1
    
    x_data, y_data = [], []
    for i in range(lookback, len(scaled_data)):  # Creates sequence of 100 past days in x_data (input data) and the next day as y_data (output data)
        x_data.append(scaled_data[i - lookback : i])
        y_data.append(scaled_data[i])
    
    if len(x_data) == 0:  # If data is too short
        st.error("Insufficient data for prediction after preprocessing.")
        return None, None
    
    return np.array(x_data), np.array(y_data) # Returns numpy arrays 

def plot_graph(data_series, full_data, label="Series", extra_data=None, extra_label=None):
    fig = plt.figure(figsize=(12, 6))
    plt.plot(full_data.index, full_data['Close'], label="Close Price", color="blue", alpha=0.6) 
    plt.plot(data_series.index, data_series, label=label, color="orange", linewidth=2)
    
    if extra_data is not None and extra_label: # Optionally adds extra graph, for example: moving average of 250 days
        plt.plot(extra_data.index, extra_data, label=extra_label, color="green", linestyle="--")
    
    # Graph representation
    plt.title(f"{label} vs Close Price", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Price (USD)", fontsize=12)
    plt.legend()
    plt.grid(True)
    return fig


def generate_multi_day_forecast(model, stock_data, scaler, num_days=7, lookback=100):
    """
    Generate multi-day ahead forecast by iteratively feeding
    each prediction back as input for the next day's prediction.
    Also computes a simple expanding confidence interval.
    
    Parameters:
        model: Trained Keras model.
        stock_data (pd.DataFrame): Historical stock data with 'Close' column.
        scaler (MinMaxScaler): Fitted scaler for the Close prices.
        num_days (int): Number of future days to forecast.
        lookback (int): Lookback window for the model input.
    
    Returns:
        tuple: (forecast_prices, upper_bound, lower_bound) as lists.
    """
    close_values = stock_data[['Close']].values
    scaled_data = scaler.transform(close_values)  # Use transform (not fit_transform) since scaler is already fitted

    # Start with the last 'lookback' days of scaled data
    current_input = scaled_data[-lookback:].reshape(1, lookback, 1)

    forecast_scaled = []
    for _ in range(num_days):
        pred = model.predict(current_input, verbose=0)
        forecast_scaled.append(pred[0, 0])
        # Slide the window: drop the first day, append the new prediction
        new_step = pred.reshape(1, 1, 1)
        current_input = np.concatenate([current_input[:, 1:, :], new_step], axis=1)

    # Inverse transform to get actual prices
    forecast_scaled = np.array(forecast_scaled).reshape(-1, 1)
    forecast_prices = scaler.inverse_transform(forecast_scaled).flatten()

    # Compute confidence intervals: uncertainty grows with each future day
    base_std = np.std(close_values[-lookback:]) * 0.02  # 2% of recent volatility as base
    upper_bound = []
    lower_bound = []
    for i, price in enumerate(forecast_prices):
        margin = base_std * np.sqrt(i + 1)  # Expanding uncertainty
        upper_bound.append(price + margin)
        lower_bound.append(price - margin)

    return forecast_prices.tolist(), upper_bound, lower_bound


# Sets the layout of the app
st.set_page_config(page_title="Stock Market Predictor", layout="wide", initial_sidebar_state="expanded")

# Injects custom HTML to style headers, buttons and background
st.markdown("""
    <style>
    .main {background-color: #f5f5f5;}
    .stButton>button {background-color: #4CAF50; color: white;}
    .stTextInput>div>input {border-radius: 5px;}
    h1, h2, h3 {color: #2c3e50;}
    .stMetric {background-color: #333533; border-radius: 5px; padding: 10px;}
    </style>
""", unsafe_allow_html=True)


st.sidebar.title("📊 Stock Settings")  # Side bar allows user to change stock data and end date
ticker = st.sidebar.text_input("Enter Stock Ticker (e.g., TSLA, GOOG)", value="GOOG").upper()
end_date = st.sidebar.date_input("Select End Date", value=datetime.today())
start_date = end_date - timedelta(days=20*365)  # Sets start date as the past 20 years from the end date

# If predictions is not already a part of the coloumn, then it is added
if 'predictions' not in st.session_state:
    st.session_state['predictions'] = None


try:  
    model = load_model("Latest_Stock_Price_Model.keras")  # Loads the ML model
except Exception as e:
    st.error(f"Failed to load model: {str(e)}")
    st.stop()  # Handles errors while loading model and stops the app execution


st.title("📈 Stock Market Analysis & Predictions")
st.markdown(f"Analyze historical data and predict future prices for *{ticker}*. Use the sidebar to customize settings.")

with st.spinner("Fetching stock data..."):
    stock_data = fetch_stock_data(ticker, start_date, end_date) # Downloads stock data from yfinance

if stock_data is None: 
    st.stop()  # If stock data is not found, it stops the app execution

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Historical Data", "📉 Analysis", "🤖 Predictions", "📡 Technical Indicators", "📋 Watchlist & Compare"]) 


with tab1:
    st.subheader(f"{ticker} Historical Data")
    st.dataframe(stock_data.tail(500), height=400)  # Show recent data

    # CSV download button for historical data
    generate_csv_download(stock_data.tail(500), filename=f"{ticker}_historical_data.csv")


with tab2:
    st.subheader(f"{ticker} Market Analysis")
   
    if stock_data.empty or not all(col in stock_data.columns for col in ['High', 'Low', 'Close']): # Excepts errors like inconsistency in data 
        st.error("Stock data is empty or missing required columns (High, Low, Close).")
        st.stop()

    col1, col2, col3 = st.columns(3)
    try:
        with col1:
            high_value = float(stock_data['High'].iloc[-1]) # Display's the last value of the high coloumn
            st.metric("Current High", f"${high_value:.2f}")
        with col2:
            low_value = float(stock_data['Low'].iloc[-1])
            st.metric("Current Low", f"${low_value:.2f}")
        with col3:
            close_value = float(stock_data['Close'].iloc[-1])
            st.metric("Current Close", f"${close_value:.2f}")
    except Exception as e:
        st.error(f"Error displaying metrics: {str(e)}")
        st.stop()
        
    # Calculation Moving Average (MA) for different windows 
    stock_data['MA_100'] = stock_data['Close'].rolling(window=100).mean()  
    stock_data['MA_200'] = stock_data['Close'].rolling(window=200).mean()
    stock_data['MA_250'] = stock_data['Close'].rolling(window=250).mean()


    # Plotting the graphs for the moving average
    st.subheader("📉 Moving Averages")
    st.pyplot(plot_graph(stock_data['MA_100'], stock_data, "100-Day MA"))
    st.pyplot(plot_graph(stock_data['MA_200'], stock_data, "200-Day MA"))
    st.pyplot(plot_graph(stock_data['MA_250'], stock_data, "250-Day MA"))
    st.pyplot(plot_graph(stock_data['MA_100'], stock_data, "100-Day MA", stock_data['MA_250'], "250-Day MA"))

with tab3:
    st.subheader(f"{ticker} Price Predictions")
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    x_data, y_data = prepare_prediction_data(stock_data, scaler)  # Prepares the data for ML model
    
    if x_data is None or y_data is None:
        st.stop()

    with st.spinner("Generating predictions..."):
        predictions = model.predict(x_data, verbose=0) 
        inverse_predictions = scaler.inverse_transform(predictions)  # Changing the predictions back to normal
        inverse_y_test = scaler.inverse_transform(y_data)

    predicted_close = float(inverse_predictions[-1][0]) 
    last_close_price = float(stock_data['Close'].iloc[-1])  
    predicted_open = predicted_close # For simplicity
    predicted_high = predicted_close * 1.05  # 5% Increase
    predicted_low = predicted_close * 0.95  # 5% decrease

    col1, col2, col3, col4 = st.columns(4) # Displaying data 
    with col1:
        st.metric("Predicted Open", f"${predicted_open:.2f}")
    with col2:
        st.metric("Predicted High", f"${predicted_high:.2f}")
    with col3:
        st.metric("Predicted Low", f"${predicted_low:.2f}")
    with col4:
        st.metric("Predicted Close", f"${predicted_close:.2f}")

    st.subheader("Trend Outlook")  # Predicting if the stock will go up or down
    if predicted_close > last_close_price:
        st.success("🚀 The stock is predicted to go *UP*!")
    else:
        st.error("📉 The stock is predicted to go *DOWN*!")

    mse = mean_squared_error(inverse_y_test, inverse_predictions)  # Calculating the error rate 
    target_range = np.max(inverse_y_test) - np.min(inverse_predictions)
    percentage_accuracy = (1.0 - (mse / target_range)) * 100  # Converting to model accuracy percentage
    st.metric("Model Percentage Accuracy", f"{percentage_accuracy:.2f} %")

    st.subheader("Predictions vs Actual Prices")  # Plotting the graph for predictions v/s actual closing price
    fig = plt.figure(figsize=(12, 6))
    plt.plot(stock_data.index[-len(inverse_predictions):], inverse_predictions, label="Predicted Close", color="red")
    plt.plot(stock_data.index[-len(inverse_y_test):], inverse_y_test, label="Actual Close", color="blue", alpha=0.6) # aplha = for opacity
    plt.title("Predicted vs Actual Closing Prices", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Price (USD)", fontsize=12)
    plt.legend()
    plt.grid(True)
    st.pyplot(fig)

    # --- Multi-Day Forecast Section ---
    st.markdown("---")
    st.subheader("🔮 Multi-Day Forecast")
    st.markdown("Predict stock prices for the next N trading days with confidence intervals. "
                "The shaded region shows the expanding uncertainty range as we forecast further into the future.")

    forecast_days = st.slider("Select Forecast Horizon (days)", min_value=1, max_value=30, value=7, key="forecast_slider")

    with st.spinner(f"Generating {forecast_days}-day forecast..."):
        forecast_prices, upper_bound, lower_bound = generate_multi_day_forecast(
            model, stock_data, scaler, num_days=forecast_days
        )

    # Create future date range (business days only)
    last_date = stock_data.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=forecast_days)

    # Plot the multi-day forecast with confidence interval
    fig_forecast = plt.figure(figsize=(12, 6))

    # Plot recent actual prices for context (last 60 days)
    recent_days = min(60, len(stock_data))
    recent_data = stock_data.tail(recent_days)
    plt.plot(recent_data.index, recent_data['Close'], label="Recent Close Price", color="blue", alpha=0.7)

    # Plot forecast line
    plt.plot(future_dates, forecast_prices, label=f"{forecast_days}-Day Forecast", color="red", linewidth=2, marker='o', markersize=4)

    # Plot confidence interval as shaded region
    plt.fill_between(future_dates, lower_bound, upper_bound, color="red", alpha=0.15, label="Confidence Interval")

    # Connect actual to forecast with a dotted line
    plt.plot([recent_data.index[-1], future_dates[0]],
             [float(recent_data['Close'].iloc[-1]), forecast_prices[0]],
             color="gray", linestyle="--", alpha=0.5)

    plt.title(f"{ticker} — {forecast_days}-Day Price Forecast", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Price (USD)", fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(fig_forecast)

    # Display forecast data in a table
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Close ($)": [f"{p:.2f}" for p in forecast_prices],
        "Lower Bound ($)": [f"{lb:.2f}" for lb in lower_bound],
        "Upper Bound ($)": [f"{ub:.2f}" for ub in upper_bound],
    })
    forecast_df = forecast_df.set_index("Date")
    st.dataframe(forecast_df, use_container_width=True)

    # Download forecast as CSV
    forecast_export = pd.DataFrame({
        "Date": future_dates,
        "Predicted_Close": forecast_prices,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
    })
    generate_csv_download(forecast_export, filename=f"{ticker}_forecast_{forecast_days}d.csv")


# --- Tab 4: Technical Indicators ---
with tab4:
    st.subheader(f"{ticker} Technical Indicators")
    st.markdown("Industry-standard technical indicators to help identify trends, momentum, and volatility.")

    close_prices = stock_data['Close'].squeeze()  # Ensure it's a 1D Series

    # --- RSI Section ---
    st.subheader("📊 Relative Strength Index (RSI)")
    st.markdown("RSI measures the speed and magnitude of recent price changes. "
                "Values **above 70** indicate the stock may be *overbought*, while values **below 30** suggest it may be *oversold*.")

    rsi_window = st.slider("RSI Window", min_value=7, max_value=28, value=14, key="rsi_window")
    rsi = compute_rsi(close_prices, window=rsi_window)

    fig_rsi = plt.figure(figsize=(12, 4))
    plt.plot(rsi.index, rsi, label=f"RSI ({rsi_window})", color="purple", linewidth=1.5)
    plt.axhline(y=70, color="red", linestyle="--", alpha=0.7, label="Overbought (70)")
    plt.axhline(y=30, color="green", linestyle="--", alpha=0.7, label="Oversold (30)")
    plt.fill_between(rsi.index, 70, 100, color="red", alpha=0.05)
    plt.fill_between(rsi.index, 0, 30, color="green", alpha=0.05)
    plt.title(f"{ticker} RSI ({rsi_window}-day)", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("RSI", fontsize=12)
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(fig_rsi)

    # Show current RSI value with interpretation
    current_rsi = rsi.dropna().iloc[-1] if not rsi.dropna().empty else None
    if current_rsi is not None:
        col_rsi1, col_rsi2 = st.columns(2)
        with col_rsi1:
            st.metric("Current RSI", f"{current_rsi:.2f}")
        with col_rsi2:
            if current_rsi > 70:
                st.warning("⚠️ Stock appears **overbought** — potential correction ahead.")
            elif current_rsi < 30:
                st.success("✅ Stock appears **oversold** — potential buying opportunity.")
            else:
                st.info("ℹ️ RSI is in the **neutral zone**.")

    st.markdown("---")

    # --- MACD Section ---
    st.subheader("📈 MACD (Moving Average Convergence Divergence)")
    st.markdown("MACD tracks the relationship between two exponential moving averages. "
                "A **bullish crossover** (MACD crossing above the signal line) suggests upward momentum, "
                "while a **bearish crossover** suggests downward momentum.")

    macd_line, signal_line, histogram = compute_macd(close_prices)

    fig_macd, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)

    # Upper chart: Close price
    ax1.plot(stock_data.index, close_prices, label="Close Price", color="blue", alpha=0.7)
    ax1.set_title(f"{ticker} Close Price", fontsize=14)
    ax1.set_ylabel("Price (USD)", fontsize=12)
    ax1.legend()
    ax1.grid(True)

    # Lower chart: MACD
    ax2.plot(macd_line.index, macd_line, label="MACD Line", color="blue", linewidth=1.5)
    ax2.plot(signal_line.index, signal_line, label="Signal Line", color="orange", linewidth=1.5)
    colors = ["green" if v >= 0 else "red" for v in histogram]
    ax2.bar(histogram.index, histogram, color=colors, alpha=0.4, label="Histogram", width=5)
    ax2.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax2.set_title("MACD", fontsize=14)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.set_ylabel("MACD Value", fontsize=12)
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    st.pyplot(fig_macd)

    # MACD signal interpretation
    if not macd_line.dropna().empty and not signal_line.dropna().empty:
        latest_macd = macd_line.dropna().iloc[-1]
        latest_signal = signal_line.dropna().iloc[-1]
        prev_macd = macd_line.dropna().iloc[-2] if len(macd_line.dropna()) > 1 else latest_macd
        prev_signal = signal_line.dropna().iloc[-2] if len(signal_line.dropna()) > 1 else latest_signal

        col_macd1, col_macd2 = st.columns(2)
        with col_macd1:
            st.metric("MACD Line", f"{latest_macd:.4f}")
        with col_macd2:
            st.metric("Signal Line", f"{latest_signal:.4f}")

        # Detect crossover
        if prev_macd <= prev_signal and latest_macd > latest_signal:
            st.success("🟢 **Bullish Crossover** detected — MACD just crossed above the Signal line!")
        elif prev_macd >= prev_signal and latest_macd < latest_signal:
            st.error("🔴 **Bearish Crossover** detected — MACD just crossed below the Signal line!")
        elif latest_macd > latest_signal:
            st.info("📈 MACD is **above** the Signal line — bullish momentum.")
        else:
            st.info("📉 MACD is **below** the Signal line — bearish momentum.")

    st.markdown("---")

    # --- Bollinger Bands Section ---
    st.subheader("📉 Bollinger Bands")
    st.markdown("Bollinger Bands measure price volatility. When the price moves close to the **upper band**, "
                "the stock may be overbought. Near the **lower band**, it may be oversold. "
                "**Band squeezes** (narrowing bands) often precede significant price moves.")

    bb_window = st.slider("Bollinger Band Window", min_value=10, max_value=50, value=20, key="bb_window")
    upper_band, middle_band, lower_band = compute_bollinger_bands(close_prices, window=bb_window)

    fig_bb = plt.figure(figsize=(12, 6))
    plt.plot(stock_data.index, close_prices, label="Close Price", color="blue", linewidth=1.2)
    plt.plot(middle_band.index, middle_band, label=f"Middle Band (SMA-{bb_window})", color="orange", linestyle="--")
    plt.plot(upper_band.index, upper_band, label="Upper Band", color="red", alpha=0.7)
    plt.plot(lower_band.index, lower_band, label="Lower Band", color="green", alpha=0.7)
    plt.fill_between(stock_data.index, upper_band, lower_band, color="gray", alpha=0.1)
    plt.title(f"{ticker} Bollinger Bands ({bb_window}-day)", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Price (USD)", fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(fig_bb)

    # Bollinger Band position interpretation
    if not upper_band.dropna().empty:
        latest_close = float(close_prices.iloc[-1])
        latest_upper = float(upper_band.dropna().iloc[-1])
        latest_lower = float(lower_band.dropna().iloc[-1])
        latest_middle = float(middle_band.dropna().iloc[-1])
        band_width = latest_upper - latest_lower

        col_bb1, col_bb2, col_bb3 = st.columns(3)
        with col_bb1:
            st.metric("Upper Band", f"${latest_upper:.2f}")
        with col_bb2:
            st.metric("Middle Band", f"${latest_middle:.2f}")
        with col_bb3:
            st.metric("Lower Band", f"${latest_lower:.2f}")

        # Position within bands (percentage)
        if band_width > 0:
            position_pct = ((latest_close - latest_lower) / band_width) * 100
            st.metric("Position in Band", f"{position_pct:.1f}%",
                      help="0% = at lower band, 100% = at upper band")

            if position_pct > 90:
                st.warning("⚠️ Price is near the **upper band** — may be overbought.")
            elif position_pct < 10:
                st.success("✅ Price is near the **lower band** — potential buying opportunity.")


# --- Tab 5: Watchlist & Compare ---
with tab5:
    st.subheader("📋 Watchlist & Compare")
    st.markdown("Compare multiple stocks side-by-side by entering their tickers below. "
                "Prices are **normalized to a 0–1 scale** so you can compare stocks with different price ranges.")

    # Multi-ticker input
    watchlist_input = st.text_input(
        "Enter tickers separated by commas (e.g., AAPL, MSFT, TSLA, GOOG)",
        value=f"{ticker}, AAPL, MSFT",
        key="watchlist_input"
    )

    watchlist_tickers = [t.strip().upper() for t in watchlist_input.split(",") if t.strip()]

    if len(watchlist_tickers) < 2:
        st.warning("Please enter at least 2 tickers to compare.")
    elif len(watchlist_tickers) > 8:
        st.warning("Please enter at most 8 tickers for readability.")
    else:
        compare_period = st.selectbox(
            "Comparison Period",
            ["1 Month", "3 Months", "6 Months", "1 Year", "2 Years", "5 Years"],
            index=3,
            key="compare_period"
        )

        period_map = {
            "1 Month": 30, "3 Months": 90, "6 Months": 180,
            "1 Year": 365, "2 Years": 730, "5 Years": 1825
        }
        compare_start = end_date - timedelta(days=period_map[compare_period])

        with st.spinner("Fetching comparison data..."):
            comparison_data = {}
            failed_tickers = []
            for t in watchlist_tickers:
                try:
                    data = yf.download(t, start=compare_start, end=end_date, progress=False)
                    # Flatten MultiIndex columns from newer yfinance versions
                    if isinstance(data.columns, pd.MultiIndex):
                        data.columns = data.columns.get_level_values(0)
                    if not data.empty and 'Close' in data.columns:
                        comparison_data[t] = data['Close'].squeeze()
                    else:
                        failed_tickers.append(t)
                except Exception:
                    failed_tickers.append(t)

            if failed_tickers:
                st.warning(f"Could not fetch data for: {', '.join(failed_tickers)}")

        if len(comparison_data) >= 2:
            # --- Normalized Comparison Chart ---
            st.subheader("📊 Normalized Price Comparison")
            colors = plt.cm.tab10(np.linspace(0, 1, len(comparison_data)))
            fig_compare = plt.figure(figsize=(12, 6))
            for (t, series), color in zip(comparison_data.items(), colors):
                normalized = normalize_series(series)
                plt.plot(normalized.index, normalized, label=t, linewidth=1.5, color=color)
            plt.title(f"Normalized Price Comparison — {compare_period}", fontsize=14)
            plt.xlabel("Date", fontsize=12)
            plt.ylabel("Normalized Price (0–1)", fontsize=12)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            st.pyplot(fig_compare)

            # --- Percentage Return Comparison ---
            st.subheader("📈 Cumulative Return Comparison")
            fig_returns = plt.figure(figsize=(12, 6))
            for (t, series), color in zip(comparison_data.items(), colors):
                first_valid = series.dropna().iloc[0]
                pct_return = ((series - first_valid) / first_valid) * 100
                plt.plot(pct_return.index, pct_return, label=t, linewidth=1.5, color=color)
            plt.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
            plt.title(f"Cumulative Return (%) — {compare_period}", fontsize=14)
            plt.xlabel("Date", fontsize=12)
            plt.ylabel("Return (%)", fontsize=12)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            st.pyplot(fig_returns)

            # --- Summary Table ---
            st.subheader("📋 Performance Summary")
            summary_rows = []
            for t, series in comparison_data.items():
                clean = series.dropna()
                if len(clean) > 1:
                    first_price = float(clean.iloc[0])
                    last_price = float(clean.iloc[-1])
                    total_return = ((last_price - first_price) / first_price) * 100
                    high_price = float(clean.max())
                    low_price = float(clean.min())
                    volatility = float(clean.pct_change().std() * np.sqrt(252) * 100)  # Annualized volatility
                    summary_rows.append({
                        "Ticker": t,
                        "Start Price ($)": f"{first_price:.2f}",
                        "End Price ($)": f"{last_price:.2f}",
                        "Return (%)": f"{total_return:+.2f}",
                        "Period High ($)": f"{high_price:.2f}",
                        "Period Low ($)": f"{low_price:.2f}",
                        "Annualized Volatility (%)": f"{volatility:.2f}",
                    })

            if summary_rows:
                summary_df = pd.DataFrame(summary_rows)
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

                # Download comparison summary
                generate_csv_download(summary_df, filename="watchlist_comparison.csv")
        elif comparison_data:
            st.info("Need at least 2 valid tickers for comparison.")