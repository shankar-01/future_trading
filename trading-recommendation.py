import pandas as pd
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor

# Function to fetch list of trading symbols from Binance dynamically
def get_binance_symbols():
    url = "https://api.binance.com/api/v3/exchangeInfo"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        return [s['symbol'] for s in data['symbols'] if s['symbol'].endswith("USDT")]
    except requests.exceptions.RequestException as e:
        print(f"Error fetching symbols: {e}")
        return []

# Function to fetch historical crypto data from Binance API
def fetch_crypto_data(symbol, interval='15m', limit=100):
    url = f'https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}'
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):  # API error handling
            print(f"API Error for {symbol}: {data}")
            return None
        df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_asset_volume', 'trades', 'taker_base', 'taker_quote', 'ignore'])
        df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].astype(float)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df[['timestamp', 'open', 'high', 'low', 'close']]
    except requests.exceptions.RequestException as e:
        print(f"Network Error fetching {symbol}: {e}")
        return None

# Function to calculate ATR (Average True Range) for volatility-based stop-loss/take-profit
def calculate_atr(data, window=14):
    data['high-low'] = data['high'] - data['low']
    data['high-close'] = (data['high'] - data['close'].shift()).abs()
    data['low-close'] = (data['low'] - data['close'].shift()).abs()
    tr = data[['high-low', 'high-close', 'low-close']].max(axis=1)
    atr = tr.rolling(window=window).mean()
    return atr

# Function to calculate RSI
def calculate_rsi(data, window=14):
    delta = data['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

# Function to calculate MACD
def calculate_macd(data, short_window=12, long_window=26, signal_window=9):
    short_ema = data['close'].ewm(span=short_window, adjust=False).mean()
    long_ema = data['close'].ewm(span=long_window, adjust=False).mean()
    macd = short_ema - long_ema
    signal = macd.ewm(span=signal_window, adjust=False).mean()
    return macd, signal

# Function to calculate Bollinger Bands
def calculate_bollinger_bands(data, window=20, std_factor=2):
    rolling_mean = data['close'].rolling(window=window).mean()
    rolling_std = data['close'].rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * std_factor)
    lower_band = rolling_mean - (rolling_std * std_factor)
    return rolling_mean, upper_band, lower_band

# Function to generate trading recommendations
def make_recommendation(data, leverage=5):
    if data is None or data.empty:
        return "NO DATA", "N/A", "N/A", "N/A"

    data['ATR'] = calculate_atr(data)
    data['RSI'] = calculate_rsi(data)
    data['MACD'], data['Signal'] = calculate_macd(data)
    data['SMA_50'] = data['close'].rolling(window=50).mean()
    data['SMA_200'] = data['close'].rolling(window=200).mean()
    data['BB_Mid'], data['BB_Upper'], data['BB_Lower'] = calculate_bollinger_bands(data)

    last_close = data['close'].iloc[-1]
    last_rsi = data['RSI'].iloc[-1]
    last_macd = data['MACD'].iloc[-1]
    last_signal = data['Signal'].iloc[-1]
    last_atr = data['ATR'].iloc[-1]
    last_bb_lower = data['BB_Lower'].iloc[-1]
    last_bb_upper = data['BB_Upper'].iloc[-1]
    last_sma_50 = data['SMA_50'].iloc[-1]
    last_sma_200 = data['SMA_200'].iloc[-1]

    recommendation = "HOLD"
    stop_loss = take_profit = risk_reward_ratio = "N/A"

    # Buy Signal (Long)
    if (last_rsi < 35 and last_macd > last_signal and last_close <= last_bb_lower) or (last_sma_50 > last_sma_200):
        recommendation = "BUY"
        stop_loss = last_close - (last_atr * 1.5 / leverage)
        take_profit = last_close + (last_atr * 3 / leverage)

    # Sell Signal (Short)
    elif (last_rsi > 65 and last_macd < last_signal and last_close >= last_bb_upper) or (last_sma_50 < last_sma_200):
        recommendation = "SELL"
        stop_loss = last_close + (last_atr * 1.5 / leverage)
        take_profit = last_close - (last_atr * 3 / leverage)

    if isinstance(stop_loss, (int, float)) and isinstance(take_profit, (int, float)):
        risk_reward_ratio = round((take_profit - last_close) / (last_close - stop_loss), 2)

    return recommendation, round(stop_loss, 4) if isinstance(stop_loss, (int, float)) else "N/A", \
           round(take_profit, 4) if isinstance(take_profit, (int, float)) else "N/A", \
           risk_reward_ratio if isinstance(risk_reward_ratio, (int, float)) else "N/A"
# Main execution
if __name__ == "__main__":
    print("\nFetching crypto symbols...\n")
    crypto_symbols = get_binance_symbols()

    if not crypto_symbols:
        print("No symbols fetched. Exiting...")
        exit()

    print("\n............................................................................\n")
    
    results_list = []  # Store results for CSV

    # Fetch data in parallel
    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(fetch_crypto_data, crypto_symbols))

    for symbol, data in zip(crypto_symbols, results):
        if data is not None:
            rec, stop_loss, take_profit, rr_ratio = make_recommendation(data, leverage=5)
            results_list.append({
                "Coin": symbol,
                "Recommendation": rec,
                "Stop_Loss": stop_loss,
                "Take_Profit": take_profit,
                "Risk_Reward_Ratio": rr_ratio,
                "Latest_Close_Price": data['close'].iloc[-1] if not data.empty else "N/A"
            })

    # Convert results to DataFrame and save as CSV
    results_df = pd.DataFrame(results_list)
    results_df.to_csv("crypto_futures_recommendations.csv", index=False)
    print(results_df[results_df["Recommendation"] != "HOLD"])
    
    print("\n✅ Crypto futures recommendations saved to 'crypto_futures_recommendations.csv'!\n")