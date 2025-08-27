import yaml
import os
import pandas as pd
import numpy as np

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def calculate_var_es(prices, window, confidence):
    returns = np.log(prices / prices.shift(1)).dropna()
    var_list = []
    es_list = []
    mean_list = []
    for i in range(window, len(returns)):
        window_returns = returns.iloc[i-window:i]
        var = np.percentile(window_returns, 100 * (1 - confidence))
        es = window_returns[window_returns <= var].mean()
        mean = window_returns.mean()
        var_list.append(var)
        es_list.append(es)
        mean_list.append(mean)
    return np.array(var_list), np.array(es_list), np.array(mean_list)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Calculate historical VaR and ES.")
    parser.add_argument("--config", required=True, help="Path to risk config YAML")
    parser.add_argument("--prices_csv", required=False, help="Path to prices CSV (optional)")
    parser.add_argument("--ticker", required=False, help="Ticker symbol (optional)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    window = int(cfg.get("window", 252))
    confidence = float(cfg.get("confidence", 0.99))

    # If not provided, get from instruments config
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

    var_arr, es_arr, mean_arr = calculate_var_es(prices, window, confidence)
    es_pct = es_arr / np.abs(mean_arr)

    # Get risk_output_dir from risk config
    risk_output_dir = cfg.get("risk_output_dir", os.path.join(os.path.dirname(__file__), "results"))
    os.makedirs(risk_output_dir, exist_ok=True)
    result_csv = os.path.join(
        risk_output_dir,
        f"risk_metrics_{ticker}_{window}_{int(confidence*100)}.csv"
    )
    result_df = pd.DataFrame({
        "VaR": var_arr,
        "ES": es_arr,
        "MeanReturn": mean_arr,
        "ES_pct": es_pct
    })
    result_df.to_csv(result_csv, index=False)
    
if __name__ == "__main__":
    main()