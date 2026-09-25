# utils.py — Utility functions for Stock Market Analyzer & Predictor
# Contains technical indicator calculations, normalization, and export helpers

import pandas as pd
import numpy as np
import streamlit as st


def compute_rsi(data, window=14):
    """
    Compute Relative Strength Index (RSI).
    RSI measures the speed and magnitude of price movements.
    Values above 70 indicate overbought conditions; below 30 indicate oversold.
    
    Parameters:
        data (pd.Series): Closing price series.
        window (int): Lookback period (default 14 days).
    
    Returns:
        pd.Series: RSI values.
    """
    delta = data.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    # Use Wilder's smoothing after initial SMA
    for i in range(window, len(avg_gain)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (window - 1) + gain.iloc[i]) / window
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (window - 1) + loss.iloc[i]) / window

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(data, fast=12, slow=26, signal=9):
    """
    Compute Moving Average Convergence Divergence (MACD).
    MACD shows the relationship between two exponential moving averages
    and is used to identify trend direction and momentum.
    
    Parameters:
        data (pd.Series): Closing price series.
        fast (int): Fast EMA period (default 12).
        slow (int): Slow EMA period (default 26).
        signal (int): Signal line EMA period (default 9).
    
    Returns:
        tuple: (macd_line, signal_line, histogram) as pd.Series.
    """
    ema_fast = data.ewm(span=fast, adjust=False).mean()
    ema_slow = data.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def compute_bollinger_bands(data, window=20, num_std=2):
    """
    Compute Bollinger Bands.
    Bollinger Bands consist of a middle band (SMA) with upper and lower bands
    set at a specified number of standard deviations away, used to identify
    volatility and potential breakout points.
    
    Parameters:
        data (pd.Series): Closing price series.
        window (int): Moving average window (default 20).
        num_std (int): Number of standard deviations (default 2).
    
    Returns:
        tuple: (upper_band, middle_band, lower_band) as pd.Series.
    """
    middle_band = data.rolling(window=window).mean()
    rolling_std = data.rolling(window=window).std()

    upper_band = middle_band + (rolling_std * num_std)
    lower_band = middle_band - (rolling_std * num_std)

    return upper_band, middle_band, lower_band


def normalize_series(series):
    """
    Min-Max normalize a series to [0, 1] range for comparison charts.
    This allows comparing stocks with vastly different price ranges
    on the same chart.
    
    Parameters:
        series (pd.Series): Price series to normalize.
    
    Returns:
        pd.Series: Normalized series scaled to [0, 1].
    """
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return series * 0  # Avoid division by zero
    return (series - min_val) / (max_val - min_val)


def generate_csv_download(df, filename="stock_data.csv"):
    """
    Generate a CSV download button in Streamlit for the given DataFrame.
    
    Parameters:
        df (pd.DataFrame): Data to export.
        filename (str): Name for the downloaded file.
    """
    csv = df.to_csv(index=True)
    st.download_button(
        label="📥 Download as CSV",
        data=csv,
        file_name=filename,
        mime="text/csv",
    )
