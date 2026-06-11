"""
Backtest engine for Bank Nifty monthly long-only call/put strategy.

- Uses real spot data + Black-Scholes to simulate option prices.
- One trade per monthly cycle at most.
- Strict long-only: we buy then sell the option (close the long).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from pathlib import Path

from utils.calendar import get_monthly_expiries, get_entry_date
from data.fetcher import get_spot_on_date
from pricing.black_scholes import (
    black_scholes_price,
    estimate_historical_vol,
    choose_strike,
)
from strategy.signals import generate_signal, Signal, SignalConfig


@dataclass
class BacktestConfig:
    # Entry
    entry_days_before_expiry: int = 12
    otm_pct: float = 0.01               # 0.0 = ATM, 0.02 = ~2% OTM (directional)

    # Pricing
    risk_free_rate: float = 0.06
    use_historical_vol: bool = True
    fixed_vol: float = 0.18
    vol_lookback: int = 60
    strike_interval: int = 100

    # Risk & sizing
    initial_capital: float = 500_000.0   # INR
    risk_per_trade: float = 0.015        # 1.5% of capital at risk (premium at risk)
    lot_size: int = 15                   # Bank Nifty lot size (adjust for history)

    # Exits
    stop_loss_pct: float = -0.45         # -45% of premium paid
    target_pct: float = 1.0              # +100% of premium paid
    exit_before_expiry_days: int = 2     # Exit this many days before expiry (0 = hold to expiry)
    max_hold_days: int = 30

    # Costs (conservative for long options)
    # Round-trip cost as % of premium + fixed rupees per lot
    cost_pct_of_premium: float = 0.04    # 4% total friction (slippage + fees modeled)
    cost_fixed_per_lot: float = 80.0     # approx txn + other

    # Misc
    min_premium_to_trade: float = 50.0   # skip if modeled premium too cheap (liquidity proxy)


@dataclass
class TradeResult:
    expiry: date
    entry_date: date
    exit_date: date
    direction: str                 # "call" or "put"
    strike: float
    entry_spot: float
    exit_spot: float
    entry_premium: float
    exit_premium: float
    lots: int
    gross_pnl: float               # before costs
    costs: float
    net_pnl: float
    return_on_premium: float       # (exit - entry) / entry
    capital_before: float
    capital_after: float
    exit_reason: str


@dataclass
class BacktestResult:
    trades: List[TradeResult] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    final_capital: float = 0.0
    summary: Dict[str, Any] = field(default_factory=dict)


def _apply_costs(premium: float, lots: int, cfg: BacktestConfig) -> float:
    """Estimate total round-trip costs for the trade."""
    premium_cost = premium * lots * cfg.cost_pct_of_premium
    fixed_cost = lots * cfg.cost_fixed_per_lot
    return premium_cost + fixed_cost


def run_backtest(
    daily_df: pd.DataFrame,
    start: date,
    end: date,
    signal_cfg: Optional[SignalConfig] = None,
    bt_cfg: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """
    Run the monthly long options backtest.

    daily_df: DataFrame with 'Close' (and preferably Open/High/Low), index daily dates.
    """
    if bt_cfg is None:
        bt_cfg = BacktestConfig()
    if signal_cfg is None:
        signal_cfg = SignalConfig()

    expiries = get_monthly_expiries(start, end)
    if not expiries:
        raise ValueError("No monthly expiries found in range.")

    capital = bt_cfg.initial_capital
    equity_records: List[Dict[str, Any]] = [{"date": start, "capital": capital}]
    trades: List[TradeResult] = []

    for exp in expiries:
        entry_d = get_entry_date(exp, bt_cfg.entry_days_before_expiry)

        # Need spot data up to entry decision
        entry_spot = get_spot_on_date(daily_df, entry_d)
        if entry_spot is None or entry_spot < 1000:
            continue

        # Generate signal using history strictly up to entry
        sig: Signal = generate_signal(daily_df, pd.Timestamp(entry_d), signal_cfg)
        if sig == "flat":
            # Record flat day for equity curve continuity
            equity_records.append({"date": entry_d, "capital": capital})
            continue

        direction = "call" if sig == "long_call" else "put"
        strike = choose_strike(
            entry_spot,
            direction,  # type: ignore
            otm_pct=bt_cfg.otm_pct,
            strike_interval=bt_cfg.strike_interval,
        )

        # Volatility
        if bt_cfg.use_historical_vol:
            vol = estimate_historical_vol(daily_df["Close"], lookback=bt_cfg.vol_lookback)
        else:
            vol = bt_cfg.fixed_vol

        # Time to expiry at entry (calendar)
        days_to_exp = max((exp - entry_d).days, 1)
        T_entry = days_to_exp / 365.25

        entry_prem = black_scholes_price(
            S=entry_spot,
            K=strike,
            T=T_entry,
            r=bt_cfg.risk_free_rate,
            sigma=vol,
            option_type=direction,
        )

        if entry_prem < bt_cfg.min_premium_to_trade:
            equity_records.append({"date": entry_d, "capital": capital})
            continue

        # Position sizing: risk fixed % of capital on the premium (max loss case)
        risk_amount = capital * bt_cfg.risk_per_trade
        premium_per_lot = entry_prem * bt_cfg.lot_size
        if premium_per_lot <= 0:
            continue

        lots = int(risk_amount // premium_per_lot)
        if lots < 1:
            equity_records.append({"date": entry_d, "capital": capital})
            continue

        # Costs are paid round-trip; we model them at close for simplicity
        # (or we can deduct entry friction too — kept simple here)
        total_debit = entry_prem * lots * bt_cfg.lot_size
        # We "pay" the debit from capital conceptually
        capital_after_debit = capital - total_debit

        # Simulate forward day-by-day until exit or expiry
        current_date = entry_d
        exit_date = exp
        exit_prem = entry_prem
        exit_spot = entry_spot
        exit_reason = "expiry"

        max_date = exp - timedelta(days=bt_cfg.exit_before_expiry_days) if bt_cfg.exit_before_expiry_days > 0 else exp

        hold_days = 0
        while current_date <= exp:
            hold_days += 1
            spot = get_spot_on_date(daily_df, current_date)
            if spot is None:
                current_date += timedelta(days=1)
                continue

            days_left = max((exp - current_date).days, 0)
            T = days_left / 365.25

            current_prem = black_scholes_price(
                S=spot,
                K=strike,
                T=T,
                r=bt_cfg.risk_free_rate,
                sigma=vol,
                option_type=direction,
            )

            # Check exits
            pnl_pct = (current_prem - entry_prem) / entry_prem if entry_prem > 0 else 0.0

            should_exit = False
            reason = ""

            if pnl_pct <= bt_cfg.stop_loss_pct:
                should_exit = True
                reason = "stop_loss"
            elif pnl_pct >= bt_cfg.target_pct:
                should_exit = True
                reason = "target"
            elif current_date >= max_date:
                should_exit = True
                reason = "time_stop" if bt_cfg.exit_before_expiry_days > 0 else "expiry"
            elif hold_days >= bt_cfg.max_hold_days:
                should_exit = True
                reason = "max_hold"

            if should_exit or current_date == exp:
                exit_date = current_date
                exit_prem = current_prem if current_date < exp else max(spot - strike if direction == "call" else strike - spot, 0.0)
                exit_spot = spot
                exit_reason = reason or "expiry"
                break

            current_date += timedelta(days=1)

        # Compute P/L
        gross_pnl = (exit_prem - entry_prem) * lots * bt_cfg.lot_size
        costs = _apply_costs(entry_prem, lots, bt_cfg)   # conservative: based on entry premium
        net_pnl = gross_pnl - costs

        capital_after = capital + net_pnl   # we add net (we already notionally subtracted debit above conceptually)
        # Better capital accounting:
        # Starting capital for this trade consideration was 'capital'
        # Final = capital - total_debit + (exit_prem * lots * lot_size) - costs
        capital_after = capital - total_debit + (exit_prem * lots * bt_cfg.lot_size) - costs

        trade = TradeResult(
            expiry=exp,
            entry_date=entry_d,
            exit_date=exit_date,
            direction=direction,
            strike=strike,
            entry_spot=entry_spot,
            exit_spot=exit_spot,
            entry_premium=round(entry_prem, 2),
            exit_premium=round(exit_prem, 2),
            lots=lots,
            gross_pnl=round(gross_pnl, 2),
            costs=round(costs, 2),
            net_pnl=round(net_pnl, 2),
            return_on_premium=round((exit_prem - entry_prem) / entry_prem, 4) if entry_prem > 0 else 0.0,
            capital_before=round(capital, 2),
            capital_after=round(capital_after, 2),
            exit_reason=exit_reason,
        )
        trades.append(trade)
        capital = capital_after

        equity_records.append({"date": exit_date, "capital": capital})

    # Build equity curve
    eq_df = pd.DataFrame(equity_records)
    if not eq_df.empty:
        eq_df = eq_df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        eq_df["capital"] = eq_df["capital"].ffill()

    # Summary stats
    if trades:
        net_pnls = [t.net_pnl for t in trades]
        wins = [p for p in net_pnls if p > 0]
        losses = [p for p in net_pnls if p <= 0]

        total_return = (capital / bt_cfg.initial_capital) - 1.0
        win_rate = len(wins) / len(trades) if trades else 0.0
        avg_win = np.mean(wins) if wins else 0.0
        avg_loss = np.mean(losses) if losses else 0.0
        expectancy = np.mean(net_pnls) if net_pnls else 0.0

        peak = bt_cfg.initial_capital
        max_dd = 0.0
        running = bt_cfg.initial_capital
        for t in trades:
            running = t.capital_after
            dd = (peak - running) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
            if running > peak:
                peak = running

        summary = {
            "start_capital": bt_cfg.initial_capital,
            "final_capital": round(capital, 2),
            "total_return_pct": round(total_return * 100, 2),
            "num_trades": len(trades),
            "win_rate": round(win_rate, 4),
            "num_wins": len(wins),
            "num_losses": len(losses),
            "expectancy_per_trade": round(expectancy, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 3) if losses and sum(losses) != 0 else float("inf"),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "avg_return_on_premium": round(np.mean([t.return_on_premium for t in trades]), 4),
        }
    else:
        summary = {"start_capital": bt_cfg.initial_capital, "final_capital": round(capital, 2), "num_trades": 0}

    return BacktestResult(trades=trades, equity_curve=eq_df, final_capital=capital, summary=summary)
