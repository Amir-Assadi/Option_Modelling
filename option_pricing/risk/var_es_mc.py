import yaml
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def simulate_paths(prices, window, n_paths):
    returns = np.log(prices / prices.shift(1)).dropna()
    returns_window = returns[-window:]  # Use only the last 'window' returns
    mu = returns_window.mean()
    sigma = returns_window.std()
    S0 = prices.iloc[-1]
    dt = 1  # daily steps
    paths = np.zeros((window, n_paths))
    paths[0] = S0
    for t in range(1, window):
        rand = np.random.normal(mu * dt, sigma * np.sqrt(dt), n_paths)
        paths[t] = paths[t-1] * np.exp(rand)
    return paths

def calculate_mc_var_es(paths, confidence):
    final_returns = np.log(paths[-1] / paths[0])
    var = np.percentile(final_returns, 100 * (1 - confidence))
    es = final_returns[final_returns <= var].mean()
    mean_ret = final_returns.mean()
    es_pct = es / abs(mean_ret) if mean_ret != 0 else np.nan
    return var, es, mean_ret, es_pct, final_returns

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Monte Carlo VaR and ES.")
    parser.add_argument("--config", required=True, help="Path to risk config YAML")
    parser.add_argument("--prices_csv", required=False, help="Path to prices CSV (optional)")
    parser.add_argument("--ticker", required=False, help="Ticker symbol (optional)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    window = int(cfg.get("window", 252))
    confidence = float(cfg.get("confidence", 0.99))
    mc_paths = int(cfg.get("mc_paths", 1000))

    # Get prices and ticker from instruments config if not provided
    if args.prices_csv is None or args.ticker is None:
        from option_pricing.instruments.data import load_config as load_instr_config
        instr_cfg_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "instruments", "instruments_config.yaml")
        )
        instr_cfg = load_instr_config(instr_cfg_path)
        prices_csv = os.path.join(
            instr_cfg.get("output_dir", os.path.join(os.path.dirname(instr_cfg_path), "histor_data")),
            f"histor_prices_{instr_cfg['stock']}_{instr_cfg['start_date']}_{instr_cfg['end_date']}.csv"
        )
        ticker = instr_cfg["stock"]
    else:
        prices_csv = args.prices_csv
        ticker = args.ticker

    df = pd.read_csv(prices_csv, index_col="Date", parse_dates=True)
    prices = df[ticker].dropna()

    # Simulate paths
    paths = simulate_paths(prices, window, mc_paths)
    var, es, mean_ret, es_pct, final_returns = calculate_mc_var_es(paths, confidence)

    # Save results
    risk_output_dir = cfg.get("risk_output_dir", os.path.join(os.path.dirname(__file__), "results"))
    os.makedirs(risk_output_dir, exist_ok=True)
    result_csv = os.path.join(
        risk_output_dir,
        f"mc_risk_metrics_{ticker}_{window}_{int(confidence*100)}_{mc_paths}.csv"
    )
    pd.DataFrame({
        "VaR": [var],
        "ES": [es],
        "MeanReturn": [mean_ret],
        "ES_pct": [es_pct]
    }).to_csv(result_csv, index=False)

    # Visualize all paths, mean path in blue, paths under VaR in red
    plt.figure(figsize=(10, 6))
    # Find which paths end below VaR
    final_returns = np.log(paths[-1] / paths[0])
    under_var_mask = final_returns <= var
    # Plot all normal paths in grey
    for i in range(mc_paths):
        color = "red" if under_var_mask[i] else "grey"
        alpha = 0.5 if under_var_mask[i] else 0.2
        plt.plot(paths[:, i], color=color, alpha=alpha)
    # Plot mean path in blue
    mean_path = paths.mean(axis=1)
    plt.plot(mean_path, color="blue", linewidth=2, label="Mean Path")
    plt.title(f"Monte Carlo Simulated Price Paths ({mc_paths} paths, window={window})")
    plt.xlabel("Day")
    plt.ylabel("Simulated Price")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(risk_output_dir, f"mc_paths_{ticker}_{window}_{mc_paths}.png"))
    plt.show() 
    plt.close()

    # Visualize final returns and VaR/ES
    plt.figure(figsize=(8, 5))
    plt.hist(final_returns, bins=50, color="skyblue", edgecolor="black", alpha=0.7)
    plt.axvline(var, color="red", linestyle="--", label=f"VaR ({confidence*100:.0f}%)")
    plt.axvline(es, color="orange", linestyle="--", label="ES")
    plt.title(f"Distribution of Final Log Returns\nVaR={var:.4f}, ES={es:.4f}")
    plt.xlabel("Log Return")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(risk_output_dir, f"mc_returns_{ticker}_{window}_{mc_paths}.png"))
    plt.show()
    plt.close()

if __name__ == "__main__":
    main()