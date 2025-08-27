import pandas as pd
import numpy as np
import yaml
import os
from option_pricing.utils.logger import get_logger

logger = get_logger(__name__)

def load_vol_config(config_path: str) -> dict:
    logger.info("Loading volatility config: %s", config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    window = int(cfg.get("window", 21))
    output_dir = cfg.get("output_dir", "d:\\Option_Modelling\\option_pricing\\volatility")
    cache_ttl_days = int(cfg.get("cache_ttl_days", 1))
    logger.info("Loaded config: window=%d, output_dir=%s, cache_ttl_days=%d", window, output_dir, cache_ttl_days)
    return {"window": window, "output_dir": output_dir, "cache_ttl_days": cache_ttl_days}

def is_cache_valid(path: str, ttl_days: int) -> bool:
    if not os.path.exists(path):
        logger.debug("Cache file does not exist: %s", path)
        return False
    mtime = os.path.getmtime(path)
    age_days = (pd.Timestamp.now() - pd.Timestamp(mtime, unit="s")).days
    valid = age_days < ttl_days
    logger.debug("Cache %s valid=%s (ttl_days=%s)", path, valid, ttl_days)
    return valid

def compute_historical_vol(prices_csv: str, window: int = 21, output_path: str = None) -> pd.Series:
    logger.info("Calculating historical volatility (window=%d)", window)
    df = pd.read_csv(prices_csv, index_col="Date", parse_dates=True)
    price_col = df.columns[0]
    log_ret = np.log(df[price_col] / df[price_col].shift(1))
    vol = log_ret.rolling(window).std() * np.sqrt(252)
    vol = vol.bfill()
    vol.name = "volatility"
    if output_path:
        vol.to_csv(output_path, index_label="Date")
        logger.info("Saved historical volatility to: %s", output_path)
    return vol

def calculate_and_save_volatility(prices_csv: str, config_path: str):
    logger.info("Starting historical volatility calculation for: %s", prices_csv)
    cfg = load_vol_config(config_path)
    window = cfg["window"]
    output_dir = cfg["output_dir"]
    cache_ttl_days = cfg["cache_ttl_days"]
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(prices_csv))[0]
    output_csv = os.path.join(output_dir, f"calculated_volatility_{base}.csv")
    if is_cache_valid(output_csv, cache_ttl_days):
        logger.info("Historical volatility cache valid: %s", output_csv)
        vol_series = pd.read_csv(output_csv, index_col="Date", parse_dates=True)["volatility"]
        return output_csv, vol_series
    vol_series = compute_historical_vol(prices_csv, window, output_csv)
    logger.info("Finished historical volatility calculation.")
    return output_csv, vol_series