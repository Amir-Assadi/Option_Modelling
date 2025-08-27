import os
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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

def binomial_tree_price(S, K, T, r, q, sigma, steps, option_type="call", american=False):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)

    asset_tree = np.zeros((steps + 1, steps + 1))
    for i in range(steps + 1):
        for j in range(i + 1):
            asset_tree[j, i] = S * (u ** (i - j)) * (d ** j)

    option_tree = np.zeros_like(asset_tree)
    if option_type == "call":
        option_tree[:, steps] = np.maximum(asset_tree[:, steps] - K, 0)
    else:
        option_tree[:, steps] = np.maximum(K - asset_tree[:, steps], 0)

    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            hold = disc * (p * option_tree[j, i + 1] + (1 - p) * option_tree[j + 1, i + 1])
            if american:
                if option_type == "call":
                    exercise = np.maximum(asset_tree[j, i] - K, 0)
                else:
                    exercise = np.maximum(K - asset_tree[j, i], 0)
                option_tree[j, i] = np.maximum(hold, exercise)
            else:
                option_tree[j, i] = hold

    return option_tree[0, 0], asset_tree, option_tree

def black_scholes(S, K, T, r, q, sigma, option_type):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    return price

def visualize_tree(asset_tree, option_tree, steps, title="Binomial Option Tree"):
    _, ax = plt.subplots(figsize=(14, 7))
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_xlim(-1, steps + 2)
    ax.set_ylim(
        min(asset_tree.min(), option_tree.min()) * 0.95,
        max(asset_tree.max(), option_tree.max()) * 1.05
    )

    box_width = 0.5
    box_height = (ax.get_ylim()[1] - ax.get_ylim()[0]) / (steps + 2) / 2

    for i in range(steps + 1):
        for j in range(i + 1):
            x = i
            y = asset_tree[j, i]
            opt_y = option_tree[j, i]
            # Draw box at each node
            rect = patches.Rectangle(
                (x - box_width / 2, y - box_height),
                box_width, box_height * 2,
                linewidth=1, edgecolor='black', facecolor='white', zorder=2
            )
            ax.add_patch(rect)
            # Asset price (top half)
            ax.text(x, y + box_height * 0.5, f"{y:.2f}", ha='center', va='bottom', fontsize=8, color='blue', zorder=3)
            # Option value (bottom half)
            ax.text(x, y - box_height * 0.5, f"{opt_y:.2f}", ha='center', va='top', fontsize=8, color='green', zorder=3)
            # Draw lines to next step (down and up)
            if i < steps:
                ax.plot([x, x + 1], [y, asset_tree[j, i + 1]], color='gray', linewidth=0.7, zorder=1)
                ax.plot([x, x + 1], [y, asset_tree[j + 1, i + 1]], color='gray', linewidth=0.7, zorder=1)

    plt.tight_layout()
    plt.show()

def main():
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
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "binomial_price.csv")

    steps = int(models_cfg.get("binomial_steps", 50))
    visualize = bool(models_cfg.get("binomial_visualize", True))

    prices_csv = os.path.join(out_dir, f"histor_prices_{stock}_{start}_{end}.csv")
    rf_csv = os.path.join(out_dir, f"rf_USD_{start}_{end}.csv")
    div_csv = os.path.join(out_dir, f"dividend_yield_series_{stock}_{start}_{end}.csv")

    S = get_price(prices_csv, pricing_date)
    r = get_rf(rf_csv, pricing_date)
    q = get_div_yield(div_csv, pricing_date)
    sigma = get_volatility(vol_source, pricing_date, stock, start, end, vol_config)
    T = (expiration - pricing_date).days / 365.0
    if T <= 0:
        raise ValueError("Expiration must be after pricing_date.")

    # European price
    euro_price, euro_asset_tree, euro_option_tree = binomial_tree_price(
        S, strike, T, r, q, sigma, steps, option_type, american=False
    )
    # American price
    amer_price, amer_asset_tree, amer_option_tree = binomial_tree_price(
        S, strike, T, r, q, sigma, steps, option_type, american=True
    )
    # Black-Scholes price (control variate)
    bsm_price = black_scholes(S, strike, T, r, q, sigma, option_type)
    # Control variate adjustment (difference between American and European binomial, added to BSM)
    control_variate_price = bsm_price + (amer_price - euro_price)

    if visualize:
        visualize_tree(euro_asset_tree, euro_option_tree, steps, title="European Option Binomial Tree")
        visualize_tree(amer_asset_tree, amer_option_tree, steps, title="American Option Binomial Tree")

    result = {
        "pricing_date": pricing_date.strftime("%Y-%m-%d"),
        "expiration": expiration.strftime("%Y-%m-%d"),
        "option_type": option_type,
        "strike": strike,
        "spot": S,
        "volatility": sigma,
        "rf_rate": r,
        "div_yield": q,
        "binomial_steps": steps,
        "european_binomial_price": euro_price,
        "american_binomial_price": amer_price,
        "bsm_price": bsm_price,
        "control_variate_price": control_variate_price
    }
    pd.DataFrame([result]).to_csv(output_csv, index=False)
    print(f"Binomial tree prices saved to {output_csv}")

if __name__ == "__main__":
    main()