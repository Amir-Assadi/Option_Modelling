import os
import yaml
import pandas as pd
import numpy as np
from scipy.stats import norm

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_price(prices_csv, date):
    df = pd.read_csv(prices_csv, index_col="Date", parse_dates=True)
    return float(df.loc[:date].iloc[-1][df.columns[0]])

def get_rf(rf_csv, date):
    df = pd.read_csv(rf_csv, index_col="Date", parse_dates=True)
    rf = df.loc[:date].iloc[-1][df.columns[0]]
    return float(rf) / 100 if rf > 1 else float(rf)

def get_div_yield(div_csv, date):
    df = pd.read_csv(div_csv, index_col="Date", parse_dates=True)
    return float(df.loc[:date].iloc[-1]["dividend_yield"])

def get_volatility(vol_source, date, stock, start, end, vol_config):
    vol_dir = vol_config["output_dir"]
    if vol_source == "historical":
        vol_file = os.path.join(
            vol_dir,
            f"calculated_volatility_histor_prices_{stock}_{start}_{end}.csv"
        )
    elif vol_source == "ewma":
        vol_file = os.path.join(vol_dir, f"ewma_volatility_{stock}.csv")
    elif vol_source == "garch":
        vol_file = os.path.join(vol_dir, f"garch_volatility_{stock}.csv")
    elif vol_source == "max_likelihood":
        vol_file = os.path.join(vol_dir, f"max_likelihood_volatility_{stock}.csv")
    else:
        raise ValueError(f"Unknown volatility source: {vol_source}")
    df = pd.read_csv(vol_file, index_col="Date", parse_dates=True)
    return float(df.loc[:date].iloc[-1]["volatility"])

def black_scholes(S, K, T, r, q, sigma, option_type):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    return price

def main():
    # Load configs
    models_cfg_path = os.path.join(os.path.dirname(__file__), "models_config.yaml")
    instruments_cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "instruments",
        "instruments_config.yaml"
    )
    vol_cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "volatility",
        "volatility_config.yaml"
    )
    models_cfg = load_yaml(models_cfg_path)
    instruments_cfg = load_yaml(instruments_cfg_path)
    vol_config = load_yaml(vol_cfg_path)

    stock = instruments_cfg["stock"]
    start = instruments_cfg["start_date"]
    end = instruments_cfg["end_date"]
    out_dir = instruments_cfg["output_dir"]

    pricing_date = pd.to_datetime(models_cfg["pricing_date"])
    expiration = pd.to_datetime(models_cfg["expiration"])
    strike = float(models_cfg["strike"])
    option_type = models_cfg["option_type"]
    vol_source = models_cfg["volatility_source"]
    output_csv = models_cfg["output_csv"]

    # File paths
    prices_csv = os.path.join(out_dir, f"histor_prices_{stock}_{start}_{end}.csv")
    rf_csv = os.path.join(out_dir, f"rf_USD_{start}_{end}.csv")
    div_csv = os.path.join(out_dir, f"dividend_yield_series_{stock}_{start}_{end}.csv")

    # Get inputs
    S = get_price(prices_csv, pricing_date)
    r = get_rf(rf_csv, pricing_date)
    q = get_div_yield(div_csv, pricing_date)
    sigma = get_volatility(vol_source, pricing_date, stock, start, end, vol_config)
    T = (expiration - pricing_date).days / 365.0
    if T <= 0:
        raise ValueError("Expiration must be after pricing_date.")

    price = black_scholes(S, strike, T, r, q, sigma, option_type)

   # Save output as bs_price.csv 
    output_dir = os.path.dirname(models_cfg_path)
    output_csv = os.path.join(output_dir, "bs_price.csv")

    # Save output as bs_price.csv inside models_prices directory
    output_dir = models_cfg["output_csv"]
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "bs_price.csv")

    result = {
        "pricing_date": pricing_date.strftime("%Y-%m-%d"),
        "expiration": expiration.strftime("%Y-%m-%d"),
        "option_type": option_type,
        "strike": strike,
        "spot": S,
        "volatility": sigma,
        "rf_rate": r,
        "div_yield": q,
        "price": price
    }
    pd.DataFrame([result]).to_csv(output_csv, index=False)
    print(f"Black-Scholes price saved to {output_csv}")

if __name__ == "__main__":
    main()