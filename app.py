# # app.py

# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib

# # Load models
# risk_model = joblib.load('models/final_top15_stacking_model.pkl')

# st.set_page_config(page_title="Financial Risk Score and Portfolio Recommendation", layout="wide")
# st.title("🧠 Predict Your Financial Risk Score and Recommended Portfolio")

# st.markdown("Fill out your details below:")

# # Collect inputs
# loan_approved = st.selectbox("Was your previous loan approved?", ["Yes", "No"])
# annual_income = st.number_input("Annual Income (USD)", min_value=0.0, value=50000.0)
# credit_score = st.number_input("Credit Score (out of 850)", min_value=300, max_value=850, value=700)
# debt_to_income_ratio = st.number_input("Debt-to-Income Ratio (%)", min_value=0.0, value=30.0)
# bankruptcy_history = st.selectbox("Have you declared bankruptcy?", ["No", "Yes"])
# net_worth = st.number_input("Total Net Worth (USD)", min_value=0.0, value=70000.0)
# total_assets = st.number_input("Total Assets (USD)", min_value=0.0, value=80000.0)
# monthly_income = st.number_input("Monthly Income (USD)", min_value=0.0, value=4000.0)
# previous_loan_defaults = st.selectbox("Any previous loan defaults?", ["No", "Yes"])
# asset_to_liability_ratio = st.number_input("Asset to Liability Ratio", min_value=0.0, value=2.0)
# income_to_debt_ratio = st.number_input("Income to Debt Ratio", min_value=0.0, value=2.5)
# total_debt_to_income_ratio = st.number_input("Total Debt to Income Ratio (%)", min_value=0.0, value=35.0)
# loan_amount = st.number_input("Loan Amount (USD)", min_value=0.0, value=15000.0)
# monthly_debt_payment = st.number_input("Monthly Debt Payment (USD)", min_value=0.0, value=500.0)

# # Button click
# if st.button("Predict Risk Score and Allocate Portfolio"):
#     # Calculating log features
#     income_credit_interaction = annual_income * credit_score
#     log_income = np.log1p(annual_income)
#     log_net_worth = np.log1p(net_worth)
#     log_assets = np.log1p(total_assets)
#     log_loan_amount = np.log1p(loan_amount)
#     log_debt_payment = np.log1p(monthly_debt_payment)

#     # Prepare input dataframe
#     input_data = {
#         'LoanApproved': 1 if loan_approved == "Yes" else 0,
#         'Income_Credit_Interaction': income_credit_interaction,
#         'LogIncome': log_income,
#         'AnnualIncome': annual_income,
#         'DebtToIncomeRatio': debt_to_income_ratio,
#         'BankruptcyHistory': 1 if bankruptcy_history == "Yes" else 0,
#         'LogNetWorth': log_net_worth,
#         'TotalAssets': total_assets,
#         'LogAssets': log_assets,
#         'MonthlyIncome': monthly_income,
#         'CreditScore': credit_score,
#         'PreviousLoanDefaults': 1 if previous_loan_defaults == "Yes" else 0,
#         'AssetToLiabilityRatio': asset_to_liability_ratio,
#         'IncomeToDebtRatio': income_to_debt_ratio,
#         'TotalDebtToIncomeRatio': total_debt_to_income_ratio
#     }

#     user_df = pd.DataFrame([input_data])

#     # Predict Risk Score
#     predicted_risk_score = risk_model.predict(user_df)[0]

#     st.success(f"✅ Your predicted Financial Risk Score is: **{predicted_risk_score:.2f}**")
#     st.info("Lower Risk Score ➔ More Aggressive Investor | Higher Risk Score ➔ Conservative Investor")

#     # --- NEW --- Portfolio Allocation
#     st.subheader("📈 Recommended Investment Portfolio based on your Risk Profile")

#     # Load returns and volatility
#     returns = pd.read_csv('data/expected_returns.csv', index_col=0)
#     volatility = pd.read_csv('data/expected_volatility.csv', index_col=0)
#     data = returns.join(volatility)

#     # Allocate portfolio
#     if predicted_risk_score < 35:
#         selected = data.sort_values(by='Expected Return', ascending=False).head(5)
#     elif predicted_risk_score < 65:
#         selected = data.sort_values(by='Expected Return', ascending=False).head(7)
#     else:
#         selected = data.sort_values(by='Expected Volatility', ascending=True).head(5)

#     selected['Weight (%)'] = (1.0 / len(selected)) * 100

#     # Show portfolio
#     st.dataframe(selected[['Expected Return', 'Expected Volatility', 'Weight (%)']])

#app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pypfopt.expected_returns import mean_historical_return
from pypfopt.risk_models import CovarianceShrinkage
from pypfopt.efficient_frontier import EfficientCVaR
import os
import cvxpy as cp
# --- Page Config ---
st.set_page_config(page_title="📊 Risk Score & Portfolio Optimizer", layout="wide")
# Use free solver
cp.settings.SOLVER = "SCS"

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
            padding: 2rem;
        }
        h1, h2, h3 {
            color: #2c3e50;
        }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            font-weight: bold;
        }
        .stDataFrame {
            border: 1px solid #dee2e6;
        }
    </style>
""", unsafe_allow_html=True)

# --- Load Model ---
risk_model = joblib.load('models/final_top15_stacking_model.pkl')

# --- Function for Portfolio Allocation ---
def allocate_portfolio_cvar(risk_score, prices_folder='data/stock_prices'):
    tickers = [file.replace('.csv', '') for file in os.listdir(prices_folder) if file.endswith('.csv')]
    price_data = [pd.read_csv(f'{prices_folder}/{ticker}.csv', parse_dates=True, index_col=0)['Close'].rename(ticker) for ticker in tickers]
    price_df = pd.concat(price_data, axis=1).dropna()

    mu = mean_historical_return(price_df)
    returns = price_df.pct_change().dropna()

    if risk_score <= 40:
        alpha, risk_target = 0.90, 0.10  # Aggressive
    elif risk_score <= 60:
        alpha, risk_target = 0.95, 0.07  # Moderate
    else:
        alpha, risk_target = 0.99, 0.05  # Conservative

    ef = EfficientCVaR(mu, returns, beta=alpha)
    weights = ef.efficient_risk(target_cvar=risk_target)

    cleaned_weights = ef.clean_weights()

    allocation = pd.DataFrame.from_dict(cleaned_weights, orient='index', columns=['Allocation %'])
    allocation['Allocation %'] = allocation['Allocation %'] * 100
    return allocation[allocation['Allocation %'] > 0]




# --- Title ---
st.title("📈 Financial Risk Score & Portfolio Optimization Dashboard")

# --- Sidebar: User Inputs ---
st.sidebar.header("🧾 User Financial Profile")

loan_approved = st.sidebar.selectbox("Was your previous loan approved?", ["Yes", "No"])
annual_income = st.sidebar.number_input("Annual Income (USD)", min_value=0.0, value=50000.0)
credit_score = st.sidebar.number_input("Credit Score (out of 850)", min_value=300, max_value=850, value=700)
debt_to_income_ratio = st.sidebar.number_input("Debt-to-Income Ratio (%)", min_value=0.0, value=30.0)
bankruptcy_history = st.sidebar.selectbox("Have you declared bankruptcy?", ["No", "Yes"])
net_worth = st.sidebar.number_input("Total Net Worth (USD)", min_value=0.0, value=70000.0)
total_assets = st.sidebar.number_input("Total Assets (USD)", min_value=0.0, value=80000.0)
monthly_income = st.sidebar.number_input("Monthly Income (USD)", min_value=0.0, value=4000.0)
previous_loan_defaults = st.sidebar.selectbox("Any previous loan defaults?", ["No", "Yes"])
asset_to_liability_ratio = st.sidebar.number_input("Asset to Liability Ratio", min_value=0.0, value=2.0)
income_to_debt_ratio = st.sidebar.number_input("Income to Debt Ratio", min_value=0.0, value=2.5)
total_debt_to_income_ratio = st.sidebar.number_input("Total Debt to Income Ratio (%)", min_value=0.0, value=35.0)
loan_amount = st.sidebar.number_input("Loan Amount (USD)", min_value=0.0, value=15000.0)
monthly_debt_payment = st.sidebar.number_input("Monthly Debt Payment (USD)", min_value=0.0, value=500.0)

# --- Main App ---
if st.sidebar.button("🚀 Predict & Optimize Portfolio"):

    # --- Transform Features ---
    income_credit_interaction = annual_income * credit_score
    log_income = np.log1p(annual_income)
    log_net_worth = np.log1p(net_worth)
    log_assets = np.log1p(total_assets)
    log_loan_amount = np.log1p(loan_amount)
    log_debt_payment = np.log1p(monthly_debt_payment)

    input_data = {
        'LoanApproved': 1 if loan_approved == "Yes" else 0,
        'Income_Credit_Interaction': income_credit_interaction,
        'LogIncome': log_income,
        'AnnualIncome': annual_income,
        'DebtToIncomeRatio': debt_to_income_ratio,
        'BankruptcyHistory': 1 if bankruptcy_history == "Yes" else 0,
        'LogNetWorth': log_net_worth,
        'TotalAssets': total_assets,
        'LogAssets': log_assets,
        'MonthlyIncome': monthly_income,
        'CreditScore': credit_score,
        'PreviousLoanDefaults': 1 if previous_loan_defaults == "Yes" else 0,
        'AssetToLiabilityRatio': asset_to_liability_ratio,
        'IncomeToDebtRatio': income_to_debt_ratio,
        'TotalDebtToIncomeRatio': total_debt_to_income_ratio
    }

    user_df = pd.DataFrame([input_data])

    # --- Predict Risk Score ---
    predicted_risk_score = risk_model.predict(user_df)[0]
    st.subheader("🧠 Predicted Financial Risk Score")
    st.success(f"Your predicted financial risk score is: **{predicted_risk_score:.2f}**")

    # --- Portfolio Recommendation ---
    st.subheader("📊 Optimized Investment Portfolio")
    portfolio = allocate_portfolio_cvar(predicted_risk_score)
    st.dataframe(portfolio.style.format({"Allocation %": "{:.2f}"}))




# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# from pypfopt.expected_returns import mean_historical_return
# from pypfopt.risk_models import CovarianceShrinkage
# from pypfopt.efficient_frontier import EfficientCVaR
# import os
# import cvxpy as cp

# # --- Page Config ---
# st.set_page_config(page_title="📊 Risk Score & Portfolio Optimizer", layout="wide")

# # Use free solver
# cp.settings.SOLVER = "SCS"

# # --- Custom CSS for Styling ---
# st.markdown("""
#     <style>
#         .main {
#             background-color: #f8f9fa;
#             padding: 2rem;
#         }
#         h1, h2, h3 {
#             color: #2c3e50;
#         }
#         .stButton>button {
#             background-color: #4CAF50;
#             color: white;
#             font-weight: bold;
#         }
#         .stDataFrame {
#             border: 1px solid #dee2e6;
#         }
#     </style>
# """, unsafe_allow_html=True)

# # --- Load Model ---
# risk_model = joblib.load('models/final_top15_stacking_model.pkl')

# # --- Function for Portfolio Allocation with Reasoning ---
# def allocate_portfolio_cvar(risk_score, prices_folder='data/stock_prices'):
#     tickers = [file.replace('.csv', '') for file in os.listdir(prices_folder) if file.endswith('.csv')]
#     price_data = [pd.read_csv(f'{prices_folder}/{ticker}.csv', parse_dates=True, index_col=0)['Close'].rename(ticker) for ticker in tickers]
#     price_df = pd.concat(price_data, axis=1).dropna()

#     mu = mean_historical_return(price_df)
#     returns = price_df.pct_change().dropna()

#     if risk_score <= 30:
#         alpha, risk_target = 0.90, 0.10  # Aggressive
#     elif risk_score <= 60:
#         alpha, risk_target = 0.95, 0.07  # Moderate
#     else:
#         alpha, risk_target = 0.99, 0.05  # Conservative

#     ef = EfficientCVaR(mu, returns, beta=alpha)
#     weights = ef.efficient_risk(target_cvar=risk_target)
#     cleaned_weights = ef.clean_weights()

#     # Full list with reasoning
#     def stock_reason(weight):
#         return "✅ Selected for favorable risk-return profile" if weight > 0 else "❌ Not selected due to risk contribution or inefficiency"

#     full_weights = pd.DataFrame.from_dict(cleaned_weights, orient='index', columns=['Allocation %'])
#     full_weights['Allocation %'] = full_weights['Allocation %'] * 100
#     full_weights['Reason'] = full_weights['Allocation %'].apply(stock_reason)
#     full_weights = full_weights.sort_values(by='Allocation %', ascending=False)

#     return full_weights




# # --- Title ---
# st.title("📈 Financial Risk Score & Portfolio Optimization Dashboard")

# # --- Sidebar: User Inputs ---
# st.sidebar.header("🧾 User Financial Profile")

# loan_approved = st.sidebar.selectbox("Was your previous loan approved?", ["Yes", "No"])
# annual_income = st.sidebar.number_input("Annual Income (USD)", min_value=0.0, value=50000.0)
# credit_score = st.sidebar.number_input("Credit Score (out of 850)", min_value=300, max_value=850, value=700)
# debt_to_income_ratio = st.sidebar.number_input("Debt-to-Income Ratio (%)", min_value=0.0, value=30.0)
# bankruptcy_history = st.sidebar.selectbox("Have you declared bankruptcy?", ["No", "Yes"])
# net_worth = st.sidebar.number_input("Total Net Worth (USD)", min_value=0.0, value=70000.0)
# total_assets = st.sidebar.number_input("Total Assets (USD)", min_value=0.0, value=80000.0)
# monthly_income = st.sidebar.number_input("Monthly Income (USD)", min_value=0.0, value=4000.0)
# previous_loan_defaults = st.sidebar.selectbox("Any previous loan defaults?", ["No", "Yes"])
# asset_to_liability_ratio = st.sidebar.number_input("Asset to Liability Ratio", min_value=0.0, value=2.0)
# income_to_debt_ratio = st.sidebar.number_input("Income to Debt Ratio", min_value=0.0, value=2.5)
# total_debt_to_income_ratio = st.sidebar.number_input("Total Debt to Income Ratio (%)", min_value=0.0, value=35.0)
# loan_amount = st.sidebar.number_input("Loan Amount (USD)", min_value=0.0, value=15000.0)
# monthly_debt_payment = st.sidebar.number_input("Monthly Debt Payment (USD)", min_value=0.0, value=500.0)

# # --- Main App ---
# if st.sidebar.button("🚀 Predict & Optimize Portfolio"):

#     # --- Transform Features ---
#     income_credit_interaction = annual_income * credit_score
#     log_income = np.log1p(annual_income)
#     log_net_worth = np.log1p(net_worth)
#     log_assets = np.log1p(total_assets)
#     log_loan_amount = np.log1p(loan_amount)
#     log_debt_payment = np.log1p(monthly_debt_payment)

#     input_data = {
#         'LoanApproved': 1 if loan_approved == "Yes" else 0,
#         'Income_Credit_Interaction': income_credit_interaction,
#         'LogIncome': log_income,
#         'AnnualIncome': annual_income,
#         'DebtToIncomeRatio': debt_to_income_ratio,
#         'BankruptcyHistory': 1 if bankruptcy_history == "Yes" else 0,
#         'LogNetWorth': log_net_worth,
#         'TotalAssets': total_assets,
#         'LogAssets': log_assets,
#         'MonthlyIncome': monthly_income,
#         'CreditScore': credit_score,
#         'PreviousLoanDefaults': 1 if previous_loan_defaults == "Yes" else 0,
#         'AssetToLiabilityRatio': asset_to_liability_ratio,
#         'IncomeToDebtRatio': income_to_debt_ratio,
#         'TotalDebtToIncomeRatio': total_debt_to_income_ratio
#     }

#     user_df = pd.DataFrame([input_data])

#     # --- Predict Risk Score ---
#     predicted_risk_score = risk_model.predict(user_df)[0]
#     st.subheader("🧠 Predicted Financial Risk Score")
#     st.success(f"Your predicted financial risk score is: **{predicted_risk_score:.2f}**")

#     # --- Portfolio Recommendation with Rationale ---
#     st.subheader("📊 Optimized Investment Portfolio with Selection Reasoning")
#     portfolio_with_reasons = allocate_portfolio_cvar(predicted_risk_score)
#     st.dataframe(portfolio_with_reasons.style.format({"Allocation %": "{:.2f}"}))
