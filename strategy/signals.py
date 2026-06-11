"""
Signal generation for long-only Bank Nifty call/put.

Rules are intentionally conservative: we only take trades when there is clear directional conviction.
This is critical because long options suffer from theta decay.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional
import pandas as pd
import numpy as np


Signal = Literal["long_call", "long_put", "flat"]


@dataclass
class SignalConfig:
    ema_slow: int = 200
    ema_medium: int = 50
    ema_fast: int = 20
    rsi_period: int = 14
    rsi_lower: float = 40.0
    rsi_upper: float = 75.0
    # Require price above/below slow EMA for trend filter
    require_trend_filter: bool = True


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))


def generate_signal(
    daily_df: pd.DataFrame,
    as_of: pd.Timestamp,
    cfg: Optional[SignalConfig] = None,
) -> Signal:
    """
    Generate a directional signal using data up to (but not including) as_of if possible.

    Returns one of: "long_call", "long_put", "flat"
    """
    if cfg is None:
        cfg = SignalConfig()

    # Use data strictly before the decision point when possible
    hist = daily_df[daily_df.index < as_of].copy()
    if len(hist) < max(cfg.ema_slow, 60):
        return "flat"

    close = hist["Close"]

    ema_slow = float(_ema(close, cfg.ema_slow).iloc[-1])
    ema_med = float(_ema(close, cfg.ema_medium).iloc[-1])
    ema_fast = float(_ema(close, cfg.ema_fast).iloc[-1])
    rsi_val = float(_rsi(close, cfg.rsi_period).iloc[-1])
    last_close = float(close.iloc[-1])

    bullish_trend = last_close > ema_slow
    bearish_trend = last_close < ema_slow

    momentum_bull = ema_fast > ema_med
    momentum_bear = ema_fast < ema_med

    rsi_ok_for_call = cfg.rsi_lower < rsi_val < cfg.rsi_upper
    rsi_ok_for_put = cfg.rsi_lower < rsi_val < cfg.rsi_upper   # symmetric for starter

    if cfg.require_trend_filter:
        if bullish_trend and momentum_bull and rsi_ok_for_call:
            return "long_call"
        if bearish_trend and momentum_bear and rsi_ok_for_put:
            return "long_put"
    else:
        if momentum_bull and rsi_ok_for_call:
            return "long_call"
        if momentum_bear and rsi_ok_for_put:
            return "long_put"

    return "flat"
