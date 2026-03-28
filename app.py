import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import data_prep
import signal_utils
from cnn_model import SpectrogramCNN
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title="Financial Forecasting", layout="wide")

st.title("Financial Time Series Forecasting")
st.markdown("using STFT Spectrograms and CNN")

st.sidebar.header("Configuration")
ticker = st.sidebar.selectbox("Select Target Company", ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"])
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))

# Parameters for STFT
st.sidebar.subheader("STFT Parameters")
nperseg = st.sidebar.slider("STFT Window Length", 8, 64, 16, step=2)
noverlap = st.sidebar.slider("STFT Overlap", 0, 60, 12, step=2)
lookback = st.sidebar.slider("CNN Lookback Days (History)", 32, 128, 64, step=8)

# Load data button
if st.sidebar.button("Load and Process Data"):
    with st.spinner('Fetching Data from Yahoo Finance...'):
        df = data_prep.load_data(ticker, start_date=start_date.strftime("%Y-%m-%d"))
        st.session_state['raw_df'] = df
        
        # Prepare and Scale data
        dates, data_scaled, scaler_y, features = data_prep.prepare_data(df, ticker)
        st.session_state['dates'] = dates
        st.session_state['data_scaled'] = data_scaled
        st.session_state['scaler_y'] = scaler_y
        st.session_state['features'] = features
    st.success("Data fetched successfully!")

if 'raw_df' in st.session_state:
    st.header("1. Data Preparation")
    df = st.session_state['raw_df']
    st.write(f"Loaded {len(df)} days of data.")
    
    # Time Series Plot (Figure 1 required)
    st.subheader(f"Time Series Plot: {ticker} Close Price")
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(df.index, df[f'{ticker}_Close'], label="Close Price", color='blue')
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price")
    ax1.legend()
    st.pyplot(fig1)
    
    st.write("Other multivariate features matched: Volume, ^BSESN, USD-INR")

    st.header("2. Signal Processing (STFT)")
    features = st.session_state['features']
    data_scaled = st.session_state['data_scaled']
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Frequency Spectrum (Recent Block)")
        feature_idx = 0 # Target close price
        # Grab a recent block of data
        recent_block = data_scaled[-lookback:] 
        # Compute FFT for standard frequency spectrum (Figure 2 required)
        spectra = np.abs(np.fft.rfft(recent_block[:, feature_idx]))
        freqs = np.fft.rfftfreq(lookback, d=1.0) # Daily freq
        fig2, ax2 = plt.subplots()
        ax2.plot(freqs, spectra)
        ax2.set_title("Frequency Spectrum")
        ax2.set_xlabel("Frequency [cycles/day]")
        ax2.set_ylabel("Amplitude")
        st.pyplot(fig2)

    with col2:
        st.subheader("Spectrogram (Sliding Window)")
        f, t, Sxx = signal_utils.compute_stft(data_scaled, feature_idx, nperseg, noverlap)
        fig3, ax3 = plt.subplots()
        # Ensure Sxx has numerical values > 0 to avoid log10(0) warning
        im = ax3.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud')
        ax3.set_title(f"Spectrogram of {features[feature_idx]}")
        ax3.set_ylabel("Frequency [cycles/day]")
        ax3.set_xlabel("Time [Window shift]")
        fig3.colorbar(im, ax=ax3, label="Intensity (dB)")
        st.pyplot(fig3)

    st.header("3. CNN Model Training")
    if st.button("Train CNN Model"):
        with st.spinner("Extracting Spectrograms and generating Dataset..."):
            X, y = signal_utils.create_dataset(data_scaled, data_scaled[:, 0], lookback, horizon=1, nperseg=nperseg, noverlap=noverlap)
            
            # Split train/test (80/20)
            split = int(0.8 * len(X))
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            # Convert to PyTorch tensors
            X_train_t = torch.tensor(X_train, dtype=torch.float32)
            y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
            X_test_t = torch.tensor(X_test, dtype=torch.float32)
            y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

        # Show Architecture Diagram (Figure 4 required)
        st.subheader("CNN Architecture Diagram")
        st.code('''
[Spectrogram Input] -> 
  Conv2d(Channels=4, Filters=16, Kernel=3x3) -> ReLU -> MaxPool2d(2x2) ->
  Conv2d(Filters=32, Kernel=3x3) -> ReLU -> MaxPool2d(2x2) ->
  AdaptiveAvgPool2d(2x3) -> Flatten ->
  Linear(192 -> 64) -> ReLU -> Dropout(0.2) -> 
  Linear(64 -> 1) 
-> [Predicted Price]
        ''', language='text')

        # Model instance
        model = SpectrogramCNN(in_channels=len(features), seq_length=lookback, nperseg=nperseg)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        st.write(f"Training on {len(X_train)} windows, Testing on {len(X_test)} windows...")
        
        progress_bar = st.progress(0)
        epochs = 100
        batch_size = 32
        
        # Training Loop
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            # Simple batching
            for i in range(0, len(X_train_t), batch_size):
                batch_X = X_train_t[i:i+batch_size]
                batch_y = y_train_t[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                
            progress_bar.progress((epoch + 1) / epochs)
            
        st.success("Training Complete!")
        
        st.header("4. Analysis & Predictions")
        model.eval()
        with torch.no_grad():
            test_preds = model(X_test_t).numpy()
            
        # Inverse transform to original prices
        scaler_y = st.session_state['scaler_y']
        actual_prices = scaler_y.inverse_transform(y_test.reshape(-1, 1))
        pred_prices = scaler_y.inverse_transform(test_preds)
        
        # Calculate MSE
        mse = mean_squared_error(actual_prices, pred_prices)
        st.metric("Test Mean Squared Error (MSE)", f"{mse:.2f}")
        
        st.subheader("Prediction vs Actual Prices")
        # Align index for plotting
        test_dates = st.session_state['dates'][-len(test_preds):] # Approximate dates for test set
        
        fig4, ax4 = plt.subplots(figsize=(12, 5))
        ax4.plot(test_dates, actual_prices, label="Actual P(t)", color="blue")
        ax4.plot(test_dates, pred_prices, label="Predicted P(t)", color="orange", linestyle='dashed')
        ax4.set_xlabel("Date")
        ax4.set_ylabel("Price (INR)")
        ax4.legend()
        st.pyplot(fig4)
