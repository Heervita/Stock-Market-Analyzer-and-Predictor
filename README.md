# Stock Market Analyzer and Predictor

A Streamlit web application that provides historical stock market analysis and price predictions. This project was developed as a hands-on learning experience to explore and understand deep learning models, specifically using Keras to forecast future stock prices based on historical data.

## Features
- **Historical Data Analysis**: Fetch and view up to 20 years of historical stock data for any given ticker (e.g., TSLA, GOOG).
- **Market Analysis & Trends**: Visualize 100-day, 200-day, and 250-day moving averages (MA) to analyze market trends.
- **Deep Learning Predictions**: Uses a trained Keras model to predict the next day's stock performance (Open, High, Low, Close) and outlines the trend outlook (Up or Down).
- **Interactive UI**: Built with Streamlit for an easy-to-use and responsive user interface.

## Tech Stack
- **Python**: Core programming language.
- **Streamlit**: Web application framework.
- **Keras (TensorFlow)**: Deep learning model for stock prediction.
- **yfinance**: Stock data fetching.
- **Scikit-learn**: Data preprocessing and evaluation.
- **Matplotlib & Pandas**: Data manipulation and visualization.

## How to Run
1. Install the required dependencies:
   ```bash
   pip install streamlit pandas numpy keras matplotlib yfinance scikit-learn
   ```
2. Run the application:
   ```bash
   streamlit run stock.py
   ```