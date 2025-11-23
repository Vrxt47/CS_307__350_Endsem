import sys
import subprocess

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    import yfinance as yf
    from hmmlearn import hmm
except ImportError:
    print("Installing required packages...")
    install("yfinance")
    install("hmmlearn")
    import yfinance as yf
    from hmmlearn import hmm

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import seaborn as sns

def download_stock_data(ticker, start_date, end_date):
    print(f"Downloading data for {ticker}...")
    data = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if 'Adj Close' not in data.columns and 'Close' in data.columns:
        data['Adj Close'] = data['Close']

    data = data[['Adj Close']].copy()

    data['Daily Returns'] = data['Adj Close'].pct_change()

    data = data.dropna()

    return data

def fit_hmm_model(returns, n_components=3):
    print(f"Fitting HMM with {n_components} states...")
    model = hmm.GaussianHMM(n_components=n_components, covariance_type="full", n_iter=100, random_state=42)
    model.fit(returns)
    return model

def analyze_market_states(model, returns):
    print("\n" + "="*40)
    print(" MODEL PARAMETER ANALYSIS")
    print("="*40)

    for i in range(model.n_components):
        mean = model.means_[i][0]

        var = np.diag(model.covars_[i])[0]

        print(f"State {i}:")
        print(f"  Mean Return: {mean*100:.4f}%")
        print(f"  Volatility (Std Dev): {np.sqrt(var)*100:.4f}%")

        if mean > 0.001 and var < 0.0002:
            desc = "Bull Market (Steady Growth)"
        elif mean < 0 and var > 0.0004:
            desc = "Bear Market (High Volatility/Crash)"
        else:
            desc = "Sideways/Uncertain"
        print(f"  Interpretation: {desc}\n")

    print("\n" + "="*40)
    print(" TRANSITION MATRIX (Part 3)")
    print("="*40)
    print("Rows = Current State, Cols = Next State Probability")
    trans_df = pd.DataFrame(model.transmat_,
                            index=[f"From State {i}" for i in range(model.n_components)],
                            columns=[f"To State {i}" for i in range(model.n_components)])
    print(trans_df)

    plt.figure(figsize=(8, 6))
    sns.heatmap(trans_df, annot=True, cmap="Blues", fmt=".2f")
    plt.title("Transition Probability Matrix")
    plt.show()

def plot_market_regimes(data, hidden_states, n_components, ticker):
    plt.figure(figsize=(15, 8))

    colors = ['green', 'red', 'orange', 'blue', 'purple']

    for i in range(n_components):
        mask = (hidden_states == i)

        plt.plot(data.index[mask],
                 data['Adj Close'][mask],
                 '.',
                 label=f'State {i}',
                 color=colors[i % len(colors)],
                 markersize=3)

    plt.title(f'{ticker} Market Regimes Identified by HMM')
    plt.xlabel('Date')
    plt.ylabel('Adjusted Close Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    TICKER = "AAPL"
    START_DATE = "2010-01-01"
    END_DATE = datetime.today().strftime('%Y-%m-%d')
    N_STATES = 3

    data = download_stock_data(TICKER, START_DATE, END_DATE)

    returns = data['Daily Returns'].values.reshape(-1, 1)

    hmm_model = fit_hmm_model(returns, n_components=N_STATES)

    hidden_states = hmm_model.predict(returns)

    plot_market_regimes(data, hidden_states, N_STATES, TICKER)

    analyze_market_states(hmm_model, returns)

    print("\n" + "="*40)
    print(" FUTURE PREDICTION (Part 5)")
    print("="*40)
    last_state = hidden_states[-1]
    next_state_probs = hmm_model.transmat_[last_state]
    most_likely_next = np.argmax(next_state_probs)

    print(f"Most recent day was in State: {last_state}")
    print(f"Probabilities for tomorrow: {next_state_probs}")
    print(f"Most likely state for tomorrow: State {most_likely_next}")

if __name__ == "__main__":
    main()