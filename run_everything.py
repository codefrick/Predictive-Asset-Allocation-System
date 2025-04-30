# run_everything.py

import os
import subprocess

def run_command(cmd):
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Error running: {cmd}")
        exit(1)
    else:
        print(f"✅ Successfully ran: {cmd}")

if __name__ == "__main__":
    print("\n🚀 Step 1: Downloading Stock Data...")
    run_command("python src/download_stock_data.py")

    print("\n🚀 Step 2: Training LSTM Model...")
    run_command("python src/predict_stock_prices.py")

    print("\n🚀 Step 3: Predicting Future Prices and Calculating Returns...")
    run_command("python src/calculate_portfolio_risk.py")

    print("\n🚀 Step 4: Launching Streamlit App...")
    run_command("python -m streamlit run app.py")
