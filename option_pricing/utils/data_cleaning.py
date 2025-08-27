import pandas as pd
from option_pricing.utils.logger import get_logger

logger = get_logger(__name__)

def clean_csv(csv_path: str):
    """
    Cleans a CSV file by forward filling NaNs, dropping rows that are still all NaN,
    and removing timezone info from all datetime columns and index.
    """
    logger.info("Cleaning CSV: %s", csv_path)
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df = df.ffill()
    df = df.dropna(how="all")
    # Remove timezone from index if it's datetime
    if pd.api.types.is_datetime64_any_dtype(df.index):
        df.index = df.index.tz_localize(None)
    # Remove timezone from any datetime columns
    for col in df.select_dtypes(include=["datetime64[ns, UTC]", "datetime64[ns]"]).columns:
        df[col] = df[col].dt.tz_localize(None)
    df.to_csv(csv_path)
    logger.info("Finished cleaning CSV: %s", csv_path)