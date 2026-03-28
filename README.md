# Pattern Recognition for Financial Time Series Forecasting

**Name:** Melita Mariam Mathew

**Registration Number:** TCR24CS046

This repository contains the completion of the "Pattern Recognition for Financial Time Series Forecasting" assignment. It implements a complete end-to-end pipeline that transforms raw multivariate financial time series data into short-time spectrograms, which are then used to train a PyTorch Convolutional Neural Network (CNN) to predict future price direction.

## Features
* **Data Preparation**: Dynamically fetches historical stock prices, volume, BSE Sensex, and USD/INR exchange rate data via `yfinance`.
* **Signal Processing (STFT)**: Uses sliding windows and Short-Time Fourier Transforms (STFT) to compute frequency spectra and 2D Spectrograms of the multivariate signal.
* **Deep Learning model**: Implements a PyTorch CNN to process multi-channel spectrogram inputs array sequence $S(t,f)$ and predict continuous output $p(t + \Delta t)$.
* **Interactive UI**: Contains a fully functional [Streamlit](https://streamlit.io/) application that plots all intermediate outputs, neural network architecture, and evaluation metrics dynamically.

## Installation & Usage

1. **Clone the repository** (if someone else is downloading it):
   ```bash
   git clone <YOUR_GITHUB_URL>
   cd pattern_recognition_assignment
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   # source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install streamlit yfinance pandas numpy scipy matplotlib torch torchvision scikit-learn
   ```

4. **Run the Application**:
   ```bash
   streamlit run app.py
   ```
   *The Streamlit application will launch on `http://localhost:8501` in your browser.*
