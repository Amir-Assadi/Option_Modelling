import os
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from option_pricing.utils.logger import get_logger

logger = get_logger(__name__)

def black_scholes_price(S, K, T, r, sigma, option_type='call', q=0.0):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if option_type == 'call' else max(0.0, K - S)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    return price

def implied_volatility(option_price, S, K, T, r, option_type='call', q=0.0):
    def objective(sigma):
        return black_scholes_price(S, K, T, r, sigma, option_type, q) - option_price
    try:
        return brentq(objective, 1e-6, 5, maxiter=100)
    except Exception:
        return np.nan

def get_dividend_yield(div_csv, date):
    div_df = pd.read_csv(div_csv, index_col="Date", parse_dates=True)
    div_series = div_df.iloc[:, 0]
    date = pd.Timestamp(date).tz_localize(None)
    idx = div_series.index.tz_localize(None) if hasattr(div_series.index, "tz_localize") else div_series.index
    if date in idx or not div_series.loc[:date].empty:
        return div_series.loc[:date].iloc[-1]
    return 0.0

def get_risk_free_rate(rf_csv, date):
    rf_df = pd.read_csv(rf_csv, index_col="Date", parse_dates=True)
    rf_series = rf_df.iloc[:, 0]
    date = pd.Timestamp(date).tz_localize(None)
    idx = rf_series.index.tz_localize(None) if hasattr(rf_series.index, "tz_localize") else rf_series.index
    rf_val = rf_series.loc[:date].iloc[-1] if date in idx or not rf_series.loc[:date].empty else np.nan
    if rf_val > 1:
        rf_val = rf_val / 100
    return rf_val

def get_latest_price(stock_prices, trade_date):
    trade_date = pd.Timestamp(trade_date).tz_localize(None)
    idx = stock_prices.index.tz_localize(None) if hasattr(stock_prices.index, "tz_localize") else stock_prices.index
    if trade_date in idx:
        return stock_prices.loc[trade_date]
    elif not stock_prices.loc[:trade_date].empty:
        return stock_prices.loc[:trade_date].iloc[-1]
    else:
        return stock_prices.iloc[-1]

def calculate_and_save_implied_vol(prices_csv, options_csv, rf_csv, div_csv, output_dir, ticker):
    prices_df = pd.read_csv(prices_csv, index_col="Date", parse_dates=True)
    prices_df.index = prices_df.index.tz_localize(None)
    stock_prices = prices_df[ticker]

    options_df = pd.read_csv(options_csv, parse_dates=["expiration", "lastTradeDate"])
    options_df["expiration"] = pd.to_datetime(options_df["expiration"]).dt.tz_localize(None)
    options_df["lastTradeDate"] = pd.to_datetime(options_df["lastTradeDate"]).dt.tz_localize(None)

    results = []
    for idx, row in options_df.iterrows():
        try:
            S_date = pd.to_datetime(row["lastTradeDate"])
            S = get_latest_price(stock_prices, S_date)
            K = row["strike"]
            T = (pd.to_datetime(row["expiration"]) - S_date).days / 365.0
            price = row["lastPrice"]
            option_type = row["optionType"]
            r = get_risk_free_rate(rf_csv, S_date)
            q = get_dividend_yield(div_csv, S_date)
            if np.isnan(S) or T <= 0 or price <= 0 or np.isnan(K) or np.isnan(r):
                iv = np.nan
            else:
                iv = implied_volatility(price, S, K, T, r, option_type, q)
        except Exception:
            iv = np.nan
        results.append({
            "contractSymbol": row.get("contractSymbol", ""),
            "lastTradeDate": row["lastTradeDate"],
            "expiration": row["expiration"],
            "strike": row["strike"],
            "optionType": row["optionType"],
            "lastPrice": row["lastPrice"],
            "implied_vol": iv
        })
    iv_df = pd.DataFrame(results)
    out_path = os.path.join(output_dir, f"implied_volatility_{ticker}.csv")
    iv_df.to_csv(out_path, index=False)
    logger.info("Saved implied volatility results to: %s", out_path)
    return out_path

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Calculate and save implied volatility for options.")
    parser.add_argument("--prices_csv", required=True, help="Path to historical prices CSV")
    parser.add_argument("--options_csv", required=True, help="Path to options CSV")
    parser.add_argument("--rf_csv", required=True, help="Path to risk-free rate CSV")
    parser.add_argument("--div_csv", required=True, help="Path to dividend yield CSV")
    parser.add_argument("--output_dir", required=True, help="Directory to save output CSV")
    parser.add_argument("--ticker", required=True, help="Stock ticker symbol")
    args = parser.parse_args()
    calculate_and_save_implied_vol(
        args.prices_csv,
        args.options_csv,
        args.rf_csv,
        args.div_csv,
        args.output_dir,
        args.ticker
    )

if __name__ == "__main__":
    main()