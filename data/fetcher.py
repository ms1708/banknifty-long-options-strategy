"""
Data fetcher for Bank Nifty spot using yfinance (^NSEBANK).

Provides daily OHLC + Close suitable for backtesting monthly options strategies.
"""
from __future__ import annotations
import yfinance as yf
import pandas as pd
from datetime import date, datetime, timedelta
from typing import Optional


TICKER = "^NSEBANK"


def fetch_banknifty_daily(
    start: Optional[date | str] = None,
    end: Optional[date | str] = None,
    years_back: int = 6,
) -> pd.DataFrame:
    """
    Download daily Bank Nifty (NIFTY BANK) data.

    Returns DataFrame with columns: Open, High, Low, Close, Volume (if available)
    Index is DatetimeIndex (date).
    """
    if end is None:
        end = datetime.now().date()
    if start is None:
        start = (end - timedelta(days=int(365.25 * years_back))) if isinstance(end, date) else None

    if isinstance(start, date):
        start = start.isoformat()
    if isinstance(end, date):
        end = end.isoformat()

    df = yf.download(
        TICKER,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,  # adjusted prices
    )

    if df.empty:
        raise RuntimeError(f"No data returned for {TICKER}. Check internet or ticker.")

    # yfinance can return MultiIndex columns even for single ticker in some versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.title)  # Open High Low Close etc.
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).normalize()
    # Ensure unique dates (yfinance occasionally can return dups in edge cases)
    df = df[~df.index.duplicated(keep="last")]
    return df


def get_spot_on_date(df: pd.DataFrame, d: date) -> Optional[float]:
    """Return the Close price on or before the given date (forward fill not used — strict or previous)."""
    mask = df.index <= pd.Timestamp(d)
    if not mask.any():
        return None
    # Use .iloc[-1] on the filtered series to guarantee scalar
    val = df.loc[mask, "Close"].iloc[-1]
    try:
        return float(val)
    except (TypeError, ValueError):
        # In case of any Series/DataFrame leakage
        if hasattr(val, "item"):
            return float(val.item())
        return float(val.iloc[0]) if hasattr(val, "iloc") else None
