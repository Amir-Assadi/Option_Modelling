import os
import yaml
import pandas as pd
import numpy as np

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

def crank_nicolson_fd(S, K, T, r, q, sigma, option_type, Smax=2, M=100, N=1000):
    # Smax: multiple of S for grid max
    # M: number of price steps
    # N: number of time steps
    S_max = S * Smax
    dt = T / N

    grid = np.zeros((M + 1, N + 1))
    S_values = np.linspace(0, S_max, M + 1)
    # Boundary conditions at expiry
    if option_type == "call":
        grid[:, -1] = np.maximum(S_values - K, 0)
    else:
        grid[:, -1] = np.maximum(K - S_values, 0)

    # Boundary conditions for S=0 and S=Smax
    if option_type == "call":
        grid[0, :] = 0
        grid[-1, :] = S_max - K * np.exp(-r * dt * np.arange(N + 1)[::-1])
    else:
        grid[0, :] = K * np.exp(-r * dt * np.arange(N + 1)[::-1])
        grid[-1, :] = 0

    # Coefficients
    for j in reversed(range(N)):
        A = np.zeros(M - 1)
        B = np.zeros(M - 1)
        C = np.zeros(M - 1)
        D = np.zeros(M - 1)
        for i in range(1, M):
            a = 0.25 * dt * (sigma ** 2 * i ** 2 - (r - q) * i)
            b = -0.5 * dt * (sigma ** 2 * i ** 2 + r)
            c = 0.25 * dt * (sigma ** 2 * i ** 2 + (r - q) * i)
            A[i - 1] = -a
            B[i - 1] = 1 - b
            C[i - 1] = -c
            D[i - 1] = a * grid[i - 1, j + 1] + (1 + b) * grid[i, j + 1] + c * grid[i + 1, j + 1]

        # Solve tridiagonal system
        # Forward sweep
        for i in range(1, M - 1):
            m = A[i] / B[i - 1]
            B[i] = B[i] - m * C[i - 1]
            D[i] = D[i] - m * D[i - 1]
        # Backward substitution
        x = np.zeros(M - 1)
        x[-1] = D[-1] / B[-1]
        for i in reversed(range(M - 2)):
            x[i] = (D[i] - C[i] * x[i + 1]) / B[i]
        grid[1:M, j] = x

    # Interpolate for S
    price = np.interp(S, S_values, grid[:, 0])
    return price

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
    output_csv = os.path.join(output_dir, "fd_price.csv")

    S = get_price(os.path.join(out_dir, f"histor_prices_{stock}_{start}_{end}.csv"), pricing_date)
    r = get_rf(os.path.join(out_dir, f"rf_USD_{start}_{end}.csv"), pricing_date)
    q = get_div_yield(os.path.join(out_dir, f"dividend_yield_series_{stock}_{start}_{end}.csv"), pricing_date)
    sigma = get_volatility(vol_source, pricing_date, stock, start, end, vol_config)
    T = (expiration - pricing_date).days / 365.0
    if T <= 0:
        raise ValueError("Expiration must be after pricing_date.")

    # FD parameters from config or defaults
    Smax = float(models_cfg.get("fd_Smax", 2))
    M = int(models_cfg.get("fd_M", 100))
    N = int(models_cfg.get("fd_N", 1000))

    price = crank_nicolson_fd(S, strike, T, r, q, sigma, option_type, Smax, M, N)

    result = {
        "pricing_date": pricing_date.strftime("%Y-%m-%d"),
        "expiration": expiration.strftime("%Y-%m-%d"),
        "option_type": option_type,
        "strike": strike,
        "spot": S,
        "volatility": sigma,
        "rf_rate": r,
        "div_yield": q,
        "fd_Smax": Smax,
        "fd_M": M,
        "fd_N": N,
        "fd_price": price
    }
    pd.DataFrame([result]).to_csv(output_csv, index=False)
    print(f"Finite difference price saved to {output_csv}")

if __name__ == "__main__":
    main()