"""Second-strategy screen: candidates that could run NEXT TO the ORB robot, judged like ORB was.

    python -m quantlab.second_edges london            # London breakout on FTMO FX + metals (5m, MT5)
    python -m quantlab.second_edges month             # turn of the month on FTMO's indices (daily, MT5)
    python -m quantlab.second_edges month-long        # turn of the month, long run (Yahoo, since 2005)
    python -m quantlab.second_edges london EURUSD XAUUSD    # only these symbols

Two ideas, textbook settings FIXED before any result (see docs/RESEARCH_LOG.md, 2026-12-02):
  * London breakout: FX and gold make their range overnight (Asia) and break it when London opens.
    "Asian range" = 0:00-8:00 London, traded 8:00-16:30 London; "London ORB" = the first hour of
    London (8:00-9:00). Stop at the other side, target 1R (like the robot), flat by 16:30 London:
    no swaps. A different session and different markets than the US ORB -> little overlap.
  * Turn of the month: long stock indices from the close before the month's last trading day to
    the close of day +3 (~4 days a month). Held overnight, so FTMO's swaps are charged.
Verdict as always: A = the long run vs B = 2025-today, as a portfolio of all markets (equal risk),
with full costs, low costs and none. Needs MT5 running (FTMO account) on this PC; month-long
needs only the internet (Yahoo).
"""
import sys
import warnings

import pandas as pd

from . import download as dl
from . import edges as E

LONDON = {
    "Asian range 1R": ("OpeningRangeBreakout", {"session": "Asia-London", "range_minutes": 480, "rr": 1.0}),
    "Asian range, no target": ("OpeningRangeBreakout", {"session": "Asia-London", "range_minutes": 480, "rr": 0.0}),
    "London ORB 60m 1R": ("OpeningRangeBreakout", {"session": "London", "range_minutes": 60, "rr": 1.0}),
}
LONDON_GROUPS = {
    "FX majors": ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"],
    "FX crosses": ["EURGBP", "EURJPY", "GBPJPY", "EURCHF", "AUDJPY"],
    "Metals": ["XAUUSD", "XAGUSD"],
}
MONTH = {"Turn of month (-1..+3)": ("TurnOfMonth", {"last_days": 1, "first_days": 3})}
MONTH_GROUPS = {"Indices": ["US500.cash", "US100.cash", "US30.cash", "GER40.cash", "UK100.cash", "JP225.cash",
                            "EU50.cash", "FRA40.cash", "AUS200.cash"]}
MONTH_LONG_GROUPS = {"US": ["SPY", "QQQ", "DIA", "IWM"], "Europe/Asia": ["^GDAXI", "^FTSE", "^N225"]}
FTMO_INDEX_SWAP_BP = 3.7          # ~9.3%/yr long-index swap on FTMO, per night (for the Yahoo long run)


def quiet(f, *a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a)


def london_costs() -> dict:
    from .costs import CostModel, flat
    return {"full": CostModel(slippage_range=0.05, impact=0),            # FTMO's per-candle spread + 5%
            "low costs": CostModel(slippage_range=0.02, impact=0),
            "no costs": flat(0)}


def month_long_costs() -> dict:
    from .costs import CostModel, flat
    s = FTMO_INDEX_SWAP_BP
    return {"full": CostModel(spread_bps=0.5, slippage_range=0.05, impact=0, swap_long_bps=s, swap_short_bps=s),
            "no swaps": CostModel(spread_bps=0.5, slippage_range=0.05, impact=0, swap_long_bps=0, swap_short_bps=0),
            "no costs": flat(0)}


def run(kind: str, symbols=None, progress=print):
    if kind == "london":
        return E.run(symbols, loader=lambda s: quiet(dl.load_bars, "MT5:" + s, "5m", "all"), progress=progress,
                     strategy_set=LONDON, costs=london_costs(), groups=LONDON_GROUPS, unit="candles")
    if kind == "month":
        return E.run(symbols, loader=E.load_mt5, progress=progress, strategy_set=MONTH, costs=E.cost_models(),
                     groups=MONTH_GROUPS)
    if kind == "month-long":
        return E.run(symbols, loader=lambda s: quiet(dl.load_bars, s, "1d"), progress=progress, strategy_set=MONTH,
                     costs=month_long_costs(), groups=MONTH_LONG_GROUPS, a_start=pd.Timestamp("2005-01-01"))
    raise ValueError(f"unknown screen {kind!r}: london, month or month-long")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("london", "month", "month-long"):
        print(__doc__)
        return
    kind, symbols = args[0], args[1:] or None
    print({"london": "Loading FTMO 5-minute candles from MT5 (first run: a few minutes per symbol)...",
           "month": "Loading FTMO daily candles from MT5...",
           "month-long": "Loading daily candles from Yahoo..."}[kind])
    markets, port, groups = run(kind, symbols)
    if markets.empty:
        print("  No markets loaded." + ("" if kind == "month-long" else " Is MT5 running and logged in to FTMO?"))
        return
    print()
    print(E.show(markets, port, groups))
    path = dl.DATA_DIR / "edges" / f"second_{kind}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    markets.to_csv(path, index=False)
    print(f"\n  Saved per-market results in {path}")


if __name__ == "__main__":
    main()
