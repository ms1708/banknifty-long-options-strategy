"""
Black-Scholes pricing for simulating Bank Nifty option premiums.

Used for realistic entry premium + daily mark-to-market of long call/put positions.
Assumes European style (index options are), constant vol (or rolling historical).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from datetime import date
import pandas as pd
from typing import Literal


OptionType = Literal["call", "put"]


def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float = 0.06,
    sigma: float = 0.18,
    option_type: OptionType = "call",
) -> float:
    """
    Black-Scholes price for a European call or put.

    Args:
        S: Current spot price
        K: Strike
        T: Time to expiry in years (days/365.25)
        r: Risk-free rate (annual, continuous)
        sigma: Volatility (annual)
        option_type: "call" or "put"

    Returns:
        Theoretical premium (price of one option unit)
    """
    if T <= 1e-8:
        # At or after expiry: intrinsic
        if option_type == "call":
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    return float(max(price, 0.0))


def estimate_historical_vol(
    closes: pd.Series,
    lookback: int = 60,
    annualize: bool = True,
) -> float:
    """
    Estimate annualized historical volatility from daily closes.
    Uses log returns std * sqrt(252).
    """
    if len(closes) < 5:
        return 0.20  # fallback ~20%

    rets = np.log(closes / closes.shift(1)).dropna()
    if len(rets) < 5:
        return 0.20

    recent = rets.tail(lookback)
    vol = recent.std()

    if annualize:
        vol = vol * np.sqrt(252)
    return float(max(vol, 0.05))  # floor at 5%


def round_to_strike(spot: float, strike_interval: int = 100) -> float:
    """Round spot to nearest typical Bank Nifty strike (100 point increments historically)."""
    return round(spot / strike_interval) * strike_interval


def choose_strike(
    spot: float,
    option_type: OptionType,
    otm_pct: float = 0.0,
    strike_interval: int = 100,
) -> float:
    """
    Choose strike for the long option.

    otm_pct > 0 means:
      - for calls: strike = spot * (1 + otm_pct)   (OTM call)
      - for puts:  strike = spot * (1 - otm_pct)   (OTM put)
    """
    target = spot * (1 + otm_pct) if option_type == "call" else spot * (1 - otm_pct)
    return round_to_strike(target, strike_interval)
