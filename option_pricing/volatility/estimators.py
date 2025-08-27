import pandas as pd
import numpy as np
from arch import arch_model
from scipy.optimize import minimize
import yaml
import os
from option_pricing.utils.logger import get_logger

logger = get_logger(__name__)

def load_vol_config(config_path: str) -> dict:
    logger.info("Loading volatility config: %s", config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    window = int(cfg.get("window", 21))
    output_dir = cfg.get("output_dir", "d:\\Option_Modelling\\option_pricing\\volatility\\vol")
    cache_ttl_days = int(cfg.get("cache_ttl_days", 1))
    ewma_lambda = float(cfg.get("ewma_lambda", 0.94))
    garch_p = int(cfg.get("garch_p", 1))
    garch_q = int(cfg.get("garch_q", 1))
    logger.info("Loaded config: window=%d, output_dir=%s, cache_ttl_days=%d, ewma_lambda=%.2f, garch_p=%d, garch_q=%d",
                window, output_dir, cache_ttl_days, ewma_lambda, garch_p, garch_q)
    return {
        "window": window,
        "output_dir": output_dir,
        "cache_ttl_days": cache_ttl_days,
        "ewma_lambda": ewma_lambda,
        "garch_p": garch_p,
        "garch_q": garch_q
    }

def is_cache_valid(path: str, ttl_days: int) -> bool:
    if not os.path.exists(path):
        logger.debug("Cache file does not exist: %s", path)
        return False
    mtime = os.path.getmtime(path)
    age_days = (pd.Timestamp.now() - pd.Timestamp(mtime, unit="s")).days
    valid = age_days < ttl_days
    logger.debug("Cache %s valid=%s (ttl_days=%s)", path, valid, ttl_days)
    return valid

def ewma_volatility(prices: pd.Series, lambda_: float = 0.94) -> pd.Series:
    logger.info("Calculating EWMA volatility")
    log_ret = np.log(prices / prices.shift(1)).dropna()
    ewma_var = []
    prev_var = log_ret.var()
    for r in log_ret:
        var = lambda_ * prev_var + (1 - lambda_) * r**2
        ewma_var.append(var)
        prev_var = var
    ewma_vol = pd.Series(np.sqrt(ewma_var), index=log_ret.index, name="volatility")
    logger.info("Finished EWMA volatility calculation")
    return ewma_vol

def garch_volatility(prices: pd.Series, p: int = 1, q: int = 1) -> pd.Series:
    logger.info("Calculating GARCH(%d,%d) volatility", p, q)
    log_ret = np.log(prices / prices.shift(1)).dropna() * 100  
    am = arch_model(log_ret, vol='Garch', p=p, q=q, rescale=False)
    res = am.fit(disp="off")
    garch_vol = res.conditional_volatility / 100  
    garch_vol.name = "volatility"
    logger.info("Finished GARCH volatility calculation")
    return garch_vol

def max_likelihood_volatility(prices: pd.Series, window: int = 21) -> pd.Series:
    logger.info("Calculating Max Likelihood volatility (window=%d)", window)
    log_ret = np.log(prices / prices.shift(1)).dropna()
    def neg_log_likelihood(sigma):
        if sigma <= 0: return np.inf
        return -np.sum(-0.5 * np.log(2 * np.pi * sigma**2) - (log_ret**2) / (2 * sigma**2))
    rolling_vol = log_ret.rolling(window).apply(
         lambda x: minimize(neg_log_likelihood, x.std(), bounds=[(1e-6, None)]).x[0], raw=False
    )
    rolling_vol = rolling_vol.bfill()  # Backward fill missing values at the start
    rolling_vol.name = "volatility"
    logger.info("Finished Max Likelihood volatility calculation")
    return rolling_vol

def calculate_and_save_estimators(prices_csv: str, config_path: str, ticker: str):
    """
    Calculates and saves EWMA, GARCH, and Max Likelihood volatilities.
    Returns a dict with output file paths.
    """
    logger.info("Calculating estimator volatilities for %s", ticker)
    cfg = load_vol_config(config_path)
    window = cfg["window"]
    output_dir = cfg["output_dir"]
    cache_ttl_days = cfg["cache_ttl_days"]
    ewma_lambda = cfg["ewma_lambda"]
    garch_p = cfg["garch_p"]
    garch_q = cfg["garch_q"]
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(prices_csv, index_col="Date", parse_dates=True)
    price_col = df.columns[0]
    prices = df[price_col]

    # EWMA
    ewma_file = os.path.join(output_dir, f"ewma_volatility_{ticker}.csv")
    if not is_cache_valid(ewma_file, cache_ttl_days):
        ewma_vol = ewma_volatility(prices, lambda_=ewma_lambda)
        ewma_vol.to_csv(ewma_file, index_label="Date")
        logger.info("Saved EWMA volatility to: %s", ewma_file)
    else:
        logger.info("EWMA volatility cache valid: %s", ewma_file)

    # GARCH(1,1)
    garch_file = os.path.join(output_dir, f"garch_volatility_{ticker}.csv")
    if not is_cache_valid(garch_file, cache_ttl_days):
        garch_vol = garch_volatility(prices, p=garch_p, q=garch_q)
        garch_vol.to_csv(garch_file, index_label="Date")
        logger.info("Saved GARCH volatility to: %s", garch_file)
    else:
        logger.info("GARCH volatility cache valid: %s", garch_file)

    # Max Likelihood
    ml_file = os.path.join(output_dir, f"max_likelihood_volatility_{ticker}.csv")
    if not is_cache_valid(ml_file, cache_ttl_days):
        ml_vol = max_likelihood_volatility(prices, window=window)
        ml_vol.to_csv(ml_file, index_label="Date")
        logger.info("Saved Max Likelihood volatility to: %s", ml_file)
    else:
        logger.info("Max Likelihood volatility cache valid: %s", ml_file)

    return {
        "ewma": ewma_file,
        "garch": garch_file,
        "max_likelihood": ml_file
    }
