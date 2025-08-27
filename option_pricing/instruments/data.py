import os
from datetime import datetime, timedelta
from typing import Dict, Any

import pandas as pd
import yfinance as yf
import yaml

from option_pricing.utils.logger import get_logger
from option_pricing.utils.data_cleaning import clean_csv

logger = get_logger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    logger.info("Loading config: %s", path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cache_path(cache_dir: str, name: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    safe = name.replace("/", "_").replace(" ", "_")
    return os.path.join(cache_dir, f"{safe}.csv")


def _is_cache_valid(path: str, ttl_days: int) -> bool:
    if not os.path.exists(path):
        return False
    mtime = datetime.fromtimestamp(os.path.getmtime(path))
    valid = datetime.now() - mtime <= timedelta(days=ttl_days)
    logger.debug("Cache %s valid=%s (ttl_days=%s)", path, valid, ttl_days)
    return valid


def cached_download_price(symbol: str, start: str, end: str, cache_dir: str, ttl_days: int = 1) -> pd.DataFrame:
    """Simple CSV caching around yfinance download."""
    cache_file = _cache_path(cache_dir, f"{symbol}_{start}_{end}")
    if _is_cache_valid(cache_file, ttl_days):
        try:
            logger.info("Loading from cache: %s", cache_file)
            df = pd.read_csv(cache_file, parse_dates=["Date"], index_col="Date")
            return df
        except Exception:
            logger.exception("Failed to read cache, will re-download: %s", cache_file)

    logger.info("Downloading %s from %s to %s", symbol, start, end)
    try:
        df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=False)
    except Exception:
        logger.exception("yfinance download failed for %s", symbol)
        df = pd.DataFrame()

    # save even if empty to avoid repeated failing calls
    if df is None:
        df = pd.DataFrame()
    if not df.empty:
        df.index.name = "Date"
    try:
        df.to_csv(cache_file)
        logger.debug("Wrote cache: %s", cache_file)
    except Exception:
        logger.exception("Failed to write cache file: %s", cache_file)
    return df


def fetch_option_chain(symbol: str, expiration: str, cache_dir: str, ttl_days: int = 1) -> pd.DataFrame:
    """Fetch option chain for a symbol + expiration. Cached to CSV."""
    cache_file = _cache_path(cache_dir, f"options_{symbol}_{expiration}")
    if _is_cache_valid(cache_file, ttl_days):
        try:
            logger.info("Loading option chain from cache: %s", cache_file)
            return pd.read_csv(cache_file, parse_dates=["expiration"])
        except Exception:
            logger.exception("Failed to read option cache, will re-download: %s", cache_file)

    tk = yf.Ticker(symbol)
    try:
        oc = tk.option_chain(expiration)
    except Exception:
        logger.exception("Failed to fetch option chain for %s %s", symbol, expiration)
        pd.DataFrame().to_csv(cache_file)
        return pd.DataFrame()

    calls = oc.calls.copy()
    puts = oc.puts.copy()
    calls["optionType"] = "call"
    puts["optionType"] = "put"
    calls["expiration"] = pd.to_datetime(expiration)
    puts["expiration"] = pd.to_datetime(expiration)
    calls["underlying"] = symbol
    puts["underlying"] = symbol
    combined = pd.concat([calls, puts], ignore_index=True, sort=False)
    try:
        combined.to_csv(cache_file, index=False)
    except Exception:
        logger.exception("Failed to write option cache: %s", cache_file)
    return combined


def historical_dividend_yield(symbol: str, start: str, end: str, freq: str = "Y") -> pd.Series:
    """
    Returns a time series of trailing 12-month dividend yield for each period (year or month).
    freq: "Y" for yearly, "M" for monthly.
    """
    tk = yf.Ticker(symbol)
    hist_div = tk.dividends
    if hasattr(hist_div.index, 'tz_convert'):
        hist_div.index = hist_div.index.tz_convert(None)
    hist_price = tk.history(start=start, end=end, auto_adjust=False)
    if hasattr(hist_price.index, 'tz_convert'):
        hist_price.index = hist_price.index.tz_convert(None)
    if hist_div.empty or hist_price.empty:
        return pd.Series(dtype="float64")

    # Use period end dates (yearly or monthly)
    periods = pd.date_range(start=start, end=end, freq=freq)
    yields = []
    for dt in periods:
        # trailing 12 months window
        div_window = hist_div[(hist_div.index > dt - pd.Timedelta(days=365)) & (hist_div.index <= dt)]
        # Use close price on that date (or previous available)
        price = hist_price.loc[:dt]["Close"].iloc[-1] if not hist_price.loc[:dt].empty else None
        if price and not div_window.empty:
            yields.append(div_window.sum() / price)
        else:
            yields.append(None)
    return pd.Series(yields, index=periods, name="dividend_yield")


def fetch_risk_free_series(ticker: str, start: str, end: str, cache_dir: str, ttl_days: int = 1) -> pd.Series:
    """Fetch risk-free series for a provided ticker (if empty returns empty Series)."""
    if not ticker:
        logger.debug("No risk-free ticker provided, returning empty series.")
        return pd.Series(dtype="float64")
    logger.info("Fetching risk-free series for ticker %s", ticker)
    df = cached_download_price(ticker, start, end, cache_dir, ttl_days)
    if "Close" in df.columns:
        s = df["Close"].copy()
        s.name = ticker
        return s
    return pd.Series(dtype="float64")


def assemble_historic_dataset(config_path: str) -> Dict[str, Any]:
    logger.info("Assembling historic dataset using config %s", config_path)
    cfg = load_config(config_path)

    start = cfg.get("start_date")
    end = cfg.get("end_date")
    if not start or not end:
        logger.error("Config missing start_date or end_date")
        raise ValueError("Config must include 'start_date' and 'end_date'")

    cache_dir = cfg.get("cache_dir", os.path.join(os.path.dirname(config_path), "cache"))
    ttl_days = int(cfg.get("cache_ttl_days", 1))

    stock = cfg.get("stock")
    if not stock:
        logger.error("Config missing 'stock'")
        raise ValueError("Config must define a 'stock' symbol (e.g. AAPL).")

    # Download stock series
    raw = {}
    raw[stock] = cached_download_price(stock, start, end, cache_dir, ttl_days)

    # Build combined DataFrame on business dates between start and end-1
    date_index = pd.date_range(start=start, end=(pd.to_datetime(end) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), freq="B")
    combined = pd.DataFrame(index=date_index)

    df = raw[stock]
    if not df.empty:
        series = df["Adj Close"] if "Adj Close" in df.columns else df.get("Close")
        series.name = stock
        combined = combined.join(series, how="left")
    else:
        logger.warning("No data for %s in range %s - %s", stock, start, end)

    # Historical dividend yield time series (yearly)
    out_dir = cfg.get("output_dir", os.path.join(os.path.dirname(config_path), "histor_data"))
    os.makedirs(out_dir, exist_ok=True)
    div_yield_series = historical_dividend_yield(stock, start, end, freq="Y")
    div_yield_series_path = os.path.join(out_dir, f"dividend_yield_series_{stock}_{start}_{end}.csv")
    try:
        div_yield_series.to_csv(div_yield_series_path, index_label="Date")
        logger.info("Saved historical dividend yield series to: %s", div_yield_series_path)
        clean_csv(div_yield_series_path)
    except Exception:
        logger.exception("Failed to save historical dividend yield series to: %s", div_yield_series_path)

    # Options
    options_cfg = cfg.get("options", {})
    expiries_cfg = options_cfg.get("expirations", "all")
    options_data = pd.DataFrame()
    if expiries_cfg:
        tk = yf.Ticker(stock)
        available_exps = tk.options or []
        if expiries_cfg == "all":
            expirations = available_exps
        else:
            expirations = expiries_cfg if isinstance(expiries_cfg, list) else [expiries_cfg]
            expirations = [e for e in expirations if e in available_exps]

        for exp in expirations:
            oc = fetch_option_chain(stock, exp, cache_dir, ttl_days)
            if not oc.empty:
                options_data = pd.concat([options_data, oc], ignore_index=True, sort=False)

    # Risk-free series (if ticker provided in config)
    rfs = {}
    rf_cfg = cfg.get("risk_free", {})
    for cc, tk in (rf_cfg.items() if rf_cfg else []):
        rfs[cc] = fetch_risk_free_series(tk, start, end, cache_dir, ttl_days)

    # Save outputs
    combined_csv = os.path.join(out_dir, f"histor_prices_{stock}_{start}_{end}.csv")
    try:
        combined.to_csv(combined_csv, index=True, date_format="%Y-%m-%d", index_label="Date")
        logger.info("Saved combined prices to: %s", combined_csv)
        clean_csv(combined_csv)
    except Exception:
        logger.exception("Failed to save combined prices to: %s", combined_csv)

    options_csv = None
    if not options_data.empty:
        options_csv = os.path.join(out_dir, f"options_{stock}_{start}_{end}.csv")
        try:
            options_data.to_csv(options_csv, index=False)
            logger.info("Saved options to: %s", options_csv)
        except Exception:
            logger.exception("Failed to save options to: %s", options_csv)

    rf_csvs = {}
    for cc, series in rfs.items():
        if not series.empty:
            path = os.path.join(out_dir, f"rf_{cc}_{start}_{end}.csv")
            try:
                if isinstance(series, pd.Series):
                    series = series.to_frame()
                series.to_csv(path, index=True, date_format="%Y-%m-%d")
                rf_csvs[cc] = path
                logger.info("Saved risk-free series for %s to %s", cc, path)
                clean_csv(path)
            except Exception:
                logger.exception("Failed to save risk-free series for %s to %s", cc, path)

    return {
        "combined_prices": combined,
        "combined_csv": combined_csv,
        "options": options_data,
        "options_csv": options_csv,
        "dividend_yield_series": div_yield_series,
        "dividend_yield_series_file": div_yield_series_path,
        "risk_free_series": rfs,
        "risk_free_csvs": rf_csvs,
        "cache_dir": cache_dir,
    }

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Fetch historical GBPUSD/stock/options and cache results.")
    p.add_argument("config", help="Path to YAML config file")
    args = p.parse_args()
    res = assemble_historic_dataset(args.config)
    logger.info("Finished. combined_csv=%s options_csv=%s dividend_yield=%s", res["combined_csv"], res["options_csv"], res["dividend_yield"])