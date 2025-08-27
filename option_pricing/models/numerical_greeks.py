import os
import yaml
import pandas as pd

from option_pricing.models.binomial_tree import binomial_tree_price
from option_pricing.models.trinomial_tree import trinomial_tree_price
from option_pricing.models.monte_carlo import monte_carlo_option_price
from option_pricing.models.finite_difference import crank_nicolson_fd

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_model_inputs():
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
    option_type = models_cfg.get("option_type", "call")
    vol_source = models_cfg["volatility_source"]
    output_dir = models_cfg["output_csv"]

    prices_csv = os.path.join(out_dir, f"histor_prices_{stock}_{start}_{end}.csv")
    rf_csv = os.path.join(out_dir, f"rf_USD_{start}_{end}.csv")
    div_csv = os.path.join(out_dir, f"dividend_yield_series_{stock}_{start}_{end}.csv")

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

    S = get_price(prices_csv, pricing_date)
    r = get_rf(rf_csv, pricing_date)
    q = get_div_yield(div_csv, pricing_date)
    sigma = get_volatility(vol_source, pricing_date, stock, start, end, vol_config)
    T = (expiration - pricing_date).days / 365.0
    return S, strike, T, r, q, sigma, option_type, models_cfg, output_dir

def numerical_greeks(model_func, S, K, T, r, q, sigma, option_type, **kwargs):
    # Finite difference parameters
    ds = S * 0.01
    dv = sigma * 0.01
    dr = r * 0.01
    dt = 1 / 365

    # Delta
    price_up = model_func(S + ds, K, T, r, q, sigma, option_type, **kwargs)
    price_down = model_func(S - ds, K, T, r, q, sigma, option_type, **kwargs)
    price = model_func(S, K, T, r, q, sigma, option_type, **kwargs)
    delta = (price_up - price_down) / (2 * ds)

    # Gamma
    gamma = (price_up - 2 * price + price_down) / (ds ** 2)

    # Vega
    price_vega = model_func(S, K, T, r, q, sigma + dv, option_type, **kwargs)
    vega = (price_vega - price) / dv / 100  # per 1% change

    # Theta
    price_theta = model_func(S, K, T - dt, r, q, sigma, option_type, **kwargs)
    theta = (price_theta - price) / (-dt) / 365  # per day

    # Rho
    price_rho = model_func(S, K, T, r + dr, q, sigma, option_type, **kwargs)
    rho = (price_rho - price) / dr / 100  # per 1% change

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho
    }

def main():
    S, K, T, r, q, sigma, option_type, models_cfg, output_dir = get_model_inputs()
    os.makedirs(output_dir, exist_ok=True)

    # Binomial
    binomial_steps = int(models_cfg.get("binomial_steps", 10))
    bin_greeks = numerical_greeks(
        lambda S, K, T, r, q, sigma, option_type, **kwargs: binomial_tree_price(
            S, K, T, r, q, sigma, binomial_steps, option_type, american=False
        )[0],
        S, K, T, r, q, sigma, option_type
    )

    # Trinomial
    trinomial_steps = int(models_cfg.get("trinomial_steps", 10))
    tri_greeks = numerical_greeks(
        lambda S, K, T, r, q, sigma, option_type, **kwargs: trinomial_tree_price(
            S, K, T, r, q, sigma, trinomial_steps, option_type, american=False
        )[0],
        S, K, T, r, q, sigma, option_type
    )

    # Monte Carlo
    mc_n_sim = int(models_cfg.get("mc_n_sim", 10000))
    mc_n_steps = int(models_cfg.get("mc_n_steps", 252))
    mc_greeks = numerical_greeks(
        lambda S, K, T, r, q, sigma, option_type, **kwargs: monte_carlo_option_price(
            S, K, T, r, q, sigma, option_type, mc_n_sim, mc_n_steps
        ),
        S, K, T, r, q, sigma, option_type
    )

    # Finite Difference
    fd_Smax = float(models_cfg.get("fd_Smax", 2))
    fd_M = int(models_cfg.get("fd_M", 100))
    fd_N = int(models_cfg.get("fd_N", 1000))
    fd_greeks = numerical_greeks(
        lambda S, K, T, r, q, sigma, option_type, **kwargs: crank_nicolson_fd(
            S, K, T, r, q, sigma, option_type, fd_Smax, fd_M, fd_N
        ),
        S, K, T, r, q, sigma, option_type
    )

    result = {
        "pricing_date": models_cfg["pricing_date"],
        "expiration": models_cfg["expiration"],
        "option_type": option_type,
        "strike": K,
        "spot": S,
        "volatility": sigma,
        "rf_rate": r,
        "div_yield": q,
        "binomial_greeks": bin_greeks,
        "trinomial_greeks": tri_greeks,
        "monte_carlo_greeks": mc_greeks,
        "finite_difference_greeks": fd_greeks
    }
    output_csv = os.path.join(output_dir, "numerical_greeks.csv")
    # Flatten for CSV
    flat = {
        **{f"bin_{k}": v for k, v in bin_greeks.items()},
        **{f"tri_{k}": v for k, v in tri_greeks.items()},
        **{f"mc_{k}": v for k, v in mc_greeks.items()},
        **{f"fd_{k}": v for k, v in fd_greeks.items()},
        "pricing_date": models_cfg["pricing_date"],
        "expiration": models_cfg["expiration"],
        "option_type": option_type,
        "strike": K,
        "spot": S,
        "volatility": sigma,
        "rf_rate": r,
        "div_yield": q
    }
    pd.DataFrame([flat]).to_csv(output_csv, index=False)
    print(f"Numerical Greeks saved to {output_csv}")

if __name__ == "__main__":
    main()