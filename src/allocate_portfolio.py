# src/allocate_portfolio.py

import pandas as pd
import numpy as np

def allocate_portfolio(risk_score, returns_file, volatility_file):
    returns = pd.read_csv(returns_file, index_col=0)
    volatility = pd.read_csv(volatility_file, index_col=0)

    returns_vol = returns.join(volatility)

    # Set aggressive, moderate, conservative thresholds
    if risk_score <= 30:
        print("User Risk Profile: High Risk Tolerance (Aggressive Allocation)")
        selected = returns_vol.sort_values(by='Expected Return', ascending=False).head(5)
    elif risk_score <= 60:
        print("User Risk Profile: Medium Risk Tolerance (Moderate Allocation)")
        selected = returns_vol.sort_values(by='Expected Return', ascending=False).head(7)
    else:
        print("User Risk Profile: Low Risk Tolerance (Conservative Allocation)")
        selected = returns_vol.sort_values(by='Expected Volatility', ascending=True).head(5)

    # Simple equal weighting
    weight = 1.0 / len(selected)
    selected['Allocation %'] = weight * 100

    return selected

if __name__ == "__main__":
    user_risk_score = float(input("Enter user risk score (0–100): "))

    portfolio = allocate_portfolio(
        user_risk_score,
        returns_file='data/expected_returns.csv',
        volatility_file='data/expected_volatility.csv'
    )

    print("\nFinal Recommended Portfolio:")
    print(portfolio)
