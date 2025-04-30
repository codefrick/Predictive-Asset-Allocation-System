# import yfinance as yf
# import os

# def download_stock_data(tickers, start_date, end_date, save_path='data/stock_prices'):
#     os.makedirs(save_path, exist_ok=True)
#     for ticker in tickers:
#         print(f"Downloading {ticker}...")
#         df = yf.download(ticker, start=start_date, end=end_date)
#         df.to_csv(f"{save_path}/{ticker}.csv")   # ✅ Clean save
#     print("✅ Download Complete!")

# if __name__ == "__main__":
#     tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'JPM', 'V', 'UNH']
#     start_date = '2015-01-01'
#     end_date = '2024-01-01'
#     download_stock_data(tickers, start_date, end_date)
import yfinance as yf
import pandas as pd

# stockToPull = [
#     # Finance
#     "JPM", "BAC", "GS", "MS", "WFC",

#     # Technology
#     "AAPL", "MSFT", "GOOG", "GOOGL", "NVDA",
#     "AMD", "INTC", "CRM", "ADBE", "AVGO",
#     "QCOM", "ORCL",

#     # E-Commerce / Internet
#     "AMZN", "META", "EBAY", "NFLX", "SHOP",
#     "PYPL", "UBER", "LYFT",

#     # Automotive
#     "TSLA", "F", "GM", "NIO", "RIVN",

#     # Consumer & Retail
#     "CMG", "MCD", "SBUX", "WMT", "COST",
#     "HD", "TGT", "NKE",

#     # Healthcare
#     "UNH", "JNJ", "PFE", "MRNA", "LLY", "CVS",

#     # Energy / Utilities
#     "XOM", "CVX", "NEE", "DUK",

#     # Industrials
#     "BA", "UPS", "CAT", "DE"
# ]


stockToPull = [
    

    # 🔼 Newly Added
    "BKNG",  # Booking Holdings Inc.
    "TMO",   # Thermo Fisher Scientific
    "SQ",    # Block Inc.
    "SPOT"   # Spotify Technology
]


def download_yahoo_finance_data(stock):
    # Download historical market data
    data = yf.download(stock, start="2000-01-01", end="2024-12-31")
    
    # Remove the "Adj Close" column if it exists
    if 'Adj Close' in data.columns:
        data = data.drop(columns=['Adj Close'])
    
    # Reset index to make 'Date' a column
    data = data.reset_index()
    
    # Delete the first 3 rows
    data = data.iloc[3:]
    
    # Rename the columns
    data.columns = ['Date', 'Close', 'Open', 'Low', 'High', 'Volume']
    
    # Save the data to a CSV file
    data.to_csv(f'./data/stock_prices/{stock}.csv', index=False)
    
    print(f"Data for {stock} downloaded successfully to {stock}.csv")

for eachStock in stockToPull:
    download_yahoo_finance_data(eachStock)

# DATE, PRICE, CLOSE, HIGH, LOW, OPEN, VOLUME