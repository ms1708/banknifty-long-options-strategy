#!/usr/bin/env python3
"""
Bank Nifty Monthly Long-Only Options Strategy - Backtest Runner

Run this to execute a full historical backtest using real Bank Nifty spot data
and Black-Scholes modeled option premiums.

Only buys calls or puts (no shorting / selling of options).
"""
from __future__ import annotations
from datetime import date
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Make the project root importable so submodules (backtest/, data/, etc.) resolve cleanly
# even when running this script directly (not as installed package).
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from data.fetcher import fetch_banknifty_daily
from strategy.signals import SignalConfig
from backtest.engine import run_backtest, BacktestConfig


def main():
    print("=" * 60)
    print("Bank Nifty Monthly LONG-ONLY Call/Put Options Backtester")
    print("Strictly debit only — we buy then sell options. No writing.")
    print("=" * 60)

    # ====================== CONFIGURATION ======================
    # Backtest period
    START = date(2020, 1, 1)
    END = date(2026, 6, 10)

    # Signal configuration (tune these)
    signal_cfg = SignalConfig(
        ema_slow=200,
        ema_medium=50,
        ema_fast=20,
        rsi_period=14,
        rsi_lower=40.0,
        rsi_upper=75.0,
        require_trend_filter=True,
    )

    # Backtest & risk configuration
    bt_cfg = BacktestConfig(
        entry_days_before_expiry=12,   # When we evaluate and enter
        otm_pct=0.01,                  # 1% OTM (directional). Set 0.0 for pure ATM
        risk_free_rate=0.06,
        use_historical_vol=True,
        fixed_vol=0.18,
        vol_lookback=60,
        strike_interval=100,

        initial_capital=500_000.0,     # Starting capital in INR
        risk_per_trade=0.015,          # Risk 1.5% of capital per trade (on premium)
        lot_size=15,                   # Current/recent Bank Nifty lot size. Adjust for older periods.

        stop_loss_pct=-0.45,           # Exit if premium drops 45%
        target_pct=1.0,                # Exit if premium doubles (+100%)
        exit_before_expiry_days=2,     # Exit 2 days before expiry (avoids some pin/gamma)
        max_hold_days=25,

        cost_pct_of_premium=0.04,      # 4% modeled friction on premium
        cost_fixed_per_lot=80.0,
        min_premium_to_trade=60.0,
    )

    print(f"\nBacktest period: {START} to {END}")
    print(f"Entry ~{bt_cfg.entry_days_before_expiry} days before monthly expiry (last Tuesday)")
    print(f"Risk per trade: {bt_cfg.risk_per_trade*100:.1f}% of capital | Lot size: {bt_cfg.lot_size}")
    print(f"Stop: {bt_cfg.stop_loss_pct*100:.0f}% | Target: +{bt_cfg.target_pct*100:.0f}%")
    print(f"OTM bias: {bt_cfg.otm_pct*100:.1f}% | Exit before expiry: {bt_cfg.exit_before_expiry_days} days\n")

    # ====================== DATA ======================
    print("Fetching Bank Nifty daily data (^NSEBANK via yfinance)...")
    daily = fetch_banknifty_daily(start=START, end=END, years_back=7)
    print(f"  Loaded {len(daily)} daily bars from {daily.index[0].date()} to {daily.index[-1].date()}")

    # ====================== RUN BACKTEST ======================
    print("\nRunning backtest (monthly cycles, long call or long put only)...")
    result = run_backtest(
        daily_df=daily,
        start=START,
        end=END,
        signal_cfg=signal_cfg,
        bt_cfg=bt_cfg,
    )

    # ====================== OUTPUT ======================
    print("\n" + "=" * 60)
    print("BACKTEST SUMMARY")
    print("=" * 60)
    for k, v in result.summary.items():
        print(f"{k:28s}: {v}")

    if result.trades:
        trades_df = pd.DataFrame([{
            "expiry": t.expiry,
            "entry": t.entry_date,
            "exit": t.exit_date,
            "dir": t.direction,
            "strike": t.strike,
            "entry_spot": round(t.entry_spot, 0),
            "entry_prem": t.entry_premium,
            "exit_prem": t.exit_premium,
            "lots": t.lots,
            "net_pnl": t.net_pnl,
            "ret_on_prem": t.return_on_premium,
            "exit_reason": t.exit_reason,
        } for t in result.trades])

        print("\n--- Trade Log (first 15 + last 5) ---")
        print(trades_df.head(15).to_string(index=False))
        if len(trades_df) > 20:
            print("...")
            print(trades_df.tail(5).to_string(index=False))

        # Save artifacts
        out_dir = Path(".")
        trades_df.to_csv(out_dir / "trade_log.csv", index=False)
        print(f"\nSaved trade_log.csv ({len(trades_df)} trades)")

        # Equity curve plot
        if not result.equity_curve.empty:
            eq = result.equity_curve.set_index("date")
            plt.figure(figsize=(11, 5))
            eq["capital"].plot(title="Equity Curve (Long-only Bank Nifty Monthly Options)", grid=True)
            plt.ylabel("Portfolio Value (INR)")
            plt.tight_layout()
            plt.savefig(out_dir / "equity_curve.png", dpi=140)
            print("Saved equity_curve.png")
    else:
        print("\nNo trades taken in the period (very conservative filters).")

    print("\n" + "=" * 60)
    print("Done. Review the README for how to tune parameters and extend the strategy.")
    print("DISCLAIMER: This is a research/educational simulation only. Not financial advice.")
    print("=" * 60)


if __name__ == "__main__":
    main()
