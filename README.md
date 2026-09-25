# Stock Market Analyzer and Predictor

A Streamlit web application that provides historical stock market analysis, technical indicator dashboards, multi-day price predictions with confidence intervals, and multi-ticker comparison. This project was developed as a hands-on learning experience to explore and understand deep learning models, specifically using Keras to forecast future stock prices based on historical data.

## Features

### 📊 Historical Data Viewer
- Fetch and view up to 20 years of historical stock data for any given ticker (e.g., TSLA, GOOG).
- Download historical data as CSV for offline analysis.

### 📉 Market Analysis & Moving Averages
- Visualize 100-day, 200-day, and 250-day moving averages (MA) to analyze long-term market trends.
- View current High, Low, and Close metrics at a glance.

### 🤖 Deep Learning Predictions
- Uses a trained Keras model to predict the next day's stock performance (Open, High, Low, Close).
- Displays a trend outlook indicating whether the stock is predicted to go up or down.
- Shows model accuracy percentage based on Mean Squared Error.
- **Multi-Day Forecast**: Predict stock prices for the next 1–30 trading days with an adjustable slider.
- **Confidence Intervals**: Forecasts include an expanding uncertainty range, visualized as a shaded region on the chart.
- Download forecast results as CSV.

### 📡 Technical Indicators Dashboard
- **RSI (Relative Strength Index)**: Identify overbought (>70) and oversold (<30) conditions with an adjustable lookback window. Includes real-time signal interpretation.
- **MACD (Moving Average Convergence Divergence)**: Track trend momentum with MACD line, signal line, and histogram. Detects bullish/bearish crossovers automatically.
- **Bollinger Bands**: Measure price volatility with adjustable band width. Shows current position within the bands as a percentage.

### 📋 Watchlist & Multi-Ticker Comparison
- Compare up to 8 stocks side-by-side on normalized price and cumulative return charts.
- Select comparison periods from 1 month to 5 years.
- View a performance summary table with start/end prices, total return, period highs/lows, and annualized volatility.
- Download comparison data as CSV.

### Interactive UI
- Built with Streamlit for an easy-to-use and responsive user interface.
- Tabbed layout for organized navigation between features.
- Sidebar controls for ticker selection and date range.

## Tech Stack
- **Python**: Core programming language.
- **Streamlit**: Web application framework.
- **Keras (TensorFlow)**: Deep learning model for stock prediction.
- **yfinance**: Stock data fetching.
- **Scikit-learn**: Data preprocessing and evaluation.
- **Matplotlib & Pandas**: Data manipulation and visualization.

## Project Structure
```
├── stock.py                        # Main Streamlit application
├── utils.py                        # Utility functions (technical indicators, helpers)
├── Latest_Stock_Price_Model.keras  # Pre-trained Keras model
└── README.md                      # Project documentation
```

## How to Run
1. Install the required dependencies:
   ```bash
   pip install streamlit pandas numpy keras matplotlib yfinance scikit-learn
   ```
2. Run the application:
   ```bash
   streamlit run stock.py
   ```