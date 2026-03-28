import yfinance as yf
import pandas as pd
import numpy as np
import datetime
from sklearn.preprocessing import MinMaxScaler

def load_data(ticker, start_date="2015-01-01", end_date=None):
    if end_date is None:
        end_date = datetime.datetime.today().strftime('%Y-%m-%d')
    
    print(f"Loading data for {ticker}...")
    
    # Download main stock data
    stock = yf.download(ticker, start=start_date, end=end_date)
    # yf.download sometimes returns multi-index columns, let's flatten if so
    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = stock.columns.get_level_values(0)
        
    stock = stock[['Close', 'Volume']].rename(columns={'Close': f'{ticker}_Close', 'Volume': f'{ticker}_Volume'})
    
    # Download Sensex
    sensex = yf.download('^BSESN', start=start_date, end=end_date)
    if isinstance(sensex.columns, pd.MultiIndex):
        sensex.columns = sensex.columns.get_level_values(0)
    sensex = sensex[['Close']].rename(columns={'Close': 'Sensex'})
    
    # Download USD-INR
    usd_inr = yf.download('INR=X', start=start_date, end=end_date)
    if isinstance(usd_inr.columns, pd.MultiIndex):
        usd_inr.columns = usd_inr.columns.get_level_values(0)
    usd_inr = usd_inr[['Close']].rename(columns={'Close': 'USD_INR'})
    
    # Merge on date index
    df = stock.join(sensex, how='outer').join(usd_inr, how='outer')
    
    # Forward fill then backward fill missing values (common for disjoint holidays between markets)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # Drop rows that somehow still contain NaNs
    df.dropna(inplace=True)
    
    return df

def prepare_data(df, ticker):
    features = [f'{ticker}_Close', f'{ticker}_Volume', 'Sensex', 'USD_INR']
    data = df[features].values
    
    scaler_x = MinMaxScaler()
    data_scaled = scaler_x.fit_transform(data)
    
    # Also create a target scaler just for the closing price so we can invert later
    scaler_y = MinMaxScaler()
    close_prices = df[f'{ticker}_Close'].values.reshape(-1, 1)
    scaler_y.fit(close_prices)
    
    return df.index, data_scaled, scaler_y, features
