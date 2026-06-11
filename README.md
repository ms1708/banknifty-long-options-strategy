# Bank Nifty Monthly Long Options Strategy

**Long-only directional options strategy for Bank Nifty (debit only).**

- Buys **Call** or **Put** (never sells/writes options — no shorting of options).
- Designed around **monthly expiries only** (last Tuesday of the month, as per current NSE rules post-2024 weekly discontinuation).
- Backtests using real historical **Bank Nifty spot** data (`^NSEBANK` via yfinance) + Black-Scholes modeling for realistic option premium simulation (theta, delta effects).
- Focus: high-conviction directional entries to overcome theta decay. Skip low-conviction months.

## Key Constraints (as specified)
- Only **buy** Call or **buy** Put (single-leg long options).
- Enter and exit by buying then selling the long option position.
- No credit spreads, no naked shorts, no option writing of any kind.
- Monthly cycle only.

## Quick Start

```bash
cd banknifty_long_strategy
pip install -r requirements.txt
python run_backtest.py
```

This will:
- Download Bank Nifty daily data (multi-year).
- Simulate monthly cycles with configurable entry timing.
- Generate signals.
- Run the backtest with modeled premiums, exits, costs.
- Print performance summary + save `equity_curve.png` and `trade_log.csv`.

## How the Strategy Works (Default)

**Entry timing:** ~12 calendar days before the monthly expiry (tunable).

**Direction logic (simple but effective starting point):**
- Strong bullish bias if price is above 200-day EMA **and** short-term momentum positive (20-day EMA > 50-day EMA).
- Bearish bias for the opposite.
- Additional filter: RSI(14) between 40-75 (avoids buying calls into extreme overbought or puts into washed-out markets).
- If no clear conviction → **skip the month** (very important for long options).

**Strike selection:**
- ATM rounded to nearest 100 (typical Bank Nifty strike interval).
- Slight OTM bias possible via `otm_pct` param (e.g. 0.02 for 2% OTM calls when bullish).

**Pricing & simulation:**
- Black-Scholes (fixed or rolling historical vol) to model entry premium and daily MTM / exit value.
- On expiry day: intrinsic value.
- Conservative bid-ask / slippage modeled as % of premium + fixed points.

**Exits (any of the following first):**
- Stop loss on premium paid (e.g. -45%).
- Target profit on premium (e.g. +100% or +150%).
- Time-based: exit 2 days before expiry (optional, to avoid pin risk).
- Hold to expiry (configurable).

**Risk / Sizing:**
- Risk a fixed % of capital per trade based on premium at risk (worst case full premium loss).
- Lot size configurable (historical Bank Nifty lot size has varied; default 15 for recent periods).
- Max 1 position (monthly cycles don't overlap).

**Costs:**
- Configurable round-trip cost model (brokerage + STT/exchange fees + slippage). Defaults are conservative for options buyers.

## Configuration

Edit `run_backtest.py` or the `StrategyConfig` / `BacktestConfig` at the top:

- `entry_days_before_expiry`
- `risk_per_trade` (e.g. 0.015 = 1.5%)
- `stop_loss_pct`, `target_pct`
- `otm_pct`
- `use_historical_vol` / `fixed_vol`
- `exit_before_expiry_days`
- `initial_capital`
- `lot_size`

Experiment and walk-forward test yourself. Long options are very sensitive to timing and volatility regime.

## Performance Notes & Disclaimers

**Important:**
- This is a **simulation** using modeled option prices (Black-Scholes). Real fills will differ due to liquidity, skew, changing implied vol (IV crush/expansion), wide spreads on OTM, and exact strike availability.
- Past performance (even with real spot data) does **not** predict future results.
- Buying options has negative expectancy in many regimes due to theta. The edge must come from **strong directional accuracy + good R:R + avoiding low-conviction trades**.
- Bank Nifty lot size has changed over time. Adjust `lot_size` or implement a schedule for multi-year accuracy.
- Transaction costs, taxes (STT on sell leg, etc.), and slippage are approximated.
- Options can go to zero. Never risk money you cannot afford to lose.

Use this for **research and education**. Forward-test on paper before any real capital.

## Extending the Strategy

The code is modular:
- `data/fetcher.py` — add other data sources or 15m/1h data.
- `strategy/signals.py` — replace `generate_signal` with your own rules (ML, order flow, sector bank stock breadth, etc.).
- `pricing/black_scholes.py` — improve with local vol, term structure, or plug real historical option premiums (when you have CSV data).
- `backtest/engine.py` — add trailing stops, scale-in, volatility regime filter, or multi-leg (but keep net long single direction per rules).

## Future Ideas
- Plug in real expired option chain data for more accurate premiums.
- Add IV rank / IV percentile filter (buy calls/puts when IV low + directional).
- Sector confirmation using Bank Nifty constituents.
- Walk-forward optimization + robustness tests.
- Simple paper-trading loop (you provide live spot feed + broker order placement for long options).

## License / Use
Personal / educational use. Not financial advice.

## References
- NSE: Bank Nifty contract specifications and expiry rules (last Tuesday of month for monthly).
- yfinance for ^NSEBANK spot history.

Contributions / better signal ideas welcome via PRs if you fork or extend.
