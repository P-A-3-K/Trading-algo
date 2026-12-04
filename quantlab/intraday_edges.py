"""Intraday edge finder: textbook day-trading strategies on liquid ETFs, judged on two periods.

    python -m quantlab.intraday_edges                 # SPY QQQ IWM DIA EWG EWJ GLD SLV USO FXE FXY
    python -m quantlab.intraday_edges SPY QQQ GLD     # only these
    python -m quantlab.intraday_edges --only ORB      # only strategies whose name contains "ORB"
    python -m quantlab.intraday_edges --only "skip FOMC,exit"   # the robot's ORB vs the exit ideas
    python -m quantlab.intraday_edges --only "robot,entry"      # the robot (target 1R) vs the entry ideas
    python -m quantlab.intraday_edges --only "robot"            # the robot vs the 14:00 entry cut-off (FTMO rule)

Why ETFs: FTMO keeps only ~1 year of 5-minute history, Alpaca has 5-minute candles since 2016
for ETFs that mirror FTMO's markets (SPY ~ US500, QQQ ~ US100, GLD ~ gold, EWG ~ GER40...).
Every strategy here is flat by the close, so FTMO's overnight swaps don't apply; costs are
FTMO-like (half-spread 0.5 bp + slippage of 5% of a 5-minute candle's range), also shown with
low costs (0.25 bp + 2%) and none, to see how much the verdict depends on execution.
Same verdict as the daily edge finder: A = 2017-2024 vs B = 2025-today, and a portfolio of all
markets (equal risk, weights from A only). Needs Alpaca keys (Data page in the app).
"""
import sys

import pandas as pd

from . import download as dl
from . import edges as E

A_START = pd.Timestamp("2017-01-01")

STRATEGIES = {
    "ORB 15m": ("OpeningRangeBreakout", {"range_minutes": 15, "rr": 0.0}),
    "ORB 30m": ("OpeningRangeBreakout", {"range_minutes": 30, "rr": 0.0}),
    "ORB 60m": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0}),
    "ORB 60m skip FOMC": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0, "skip_fomc": True}),
    # Exit ideas on top of the robot's rules (60m, skip FOMC); textbook settings, fixed before testing
    "ORB exit: target 1R": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True}),
    "ORB exit: target 2R": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 2.0, "skip_fomc": True}),
    "ORB exit: break-even at 1R": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0, "skip_fomc": True, "breakeven_r": 1.0}),
    "ORB exit: trailing stop 1R": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0, "skip_fomc": True, "trail_r": 1.0}),
    "ORB exit: stop at middle": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0, "skip_fomc": True, "stop_at": "middle"}),
    "ORB exit: out at 12:00": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0, "skip_fomc": True, "exit_time": "12:00"}),
    "ORB exit: out at 14:00": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 0.0, "skip_fomc": True, "exit_time": "14:00"}),
    # Entry ideas on top of the robot since 2026-12-02 (60m, skip FOMC, target 1R); textbook, fixed before testing
    "ORB robot (1R)": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True}),
    "ORB entry: candle close": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "entry": "candle close"}),
    "ORB entry: with the gap": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "direction": "with the gap"}),
    "ORB entry: with the trend": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "direction": "with the trend"}),
    "ORB entry: narrow ranges": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "narrow_only": True}),
    "ORB entry: second chance": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "reverse": True}),
    "ORB entry: none after 12:00": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "entry_until": "12:00"}),
    # FTMO "gap trading" rule, strict reading: no new trades within 2 hours of a >= 2-hour close (16:00 NY)
    "ORB robot, no entries after 14:00": ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True,
                                                                   "entry_until": "14:00"}),
    "First/last half hour": ("IntradayMomentum", {}),
    "Late-day trend": ("IntradayMomentum", {"signal_from": "open", "signal_minutes": 300,
                                            "minutes_before_close": 60}),
    "Gap fade": ("GapFade", {}),
    "VWAP reversion": ("VwapReversion", {}),
}

GROUPS = {
    "US indices": ["SPY", "QQQ", "IWM", "DIA"],
    "Other indices": ["EWG", "EWJ"],
    "Metals": ["GLD", "SLV"],
    "Energy": ["USO"],
    "FX": ["FXE", "FXY"],
}


def cost_models() -> dict:
    from .costs import CostModel, flat
    ftmo_like = CostModel(spread_bps=0.5, extended_spread_bps=0.5, slippage_range=0.05, impact=0,
                          bar_spread=False, swap_long_bps=0.0, swap_short_bps=0.0)
    low = CostModel(spread_bps=0.25, extended_spread_bps=0.25, slippage_range=0.02, impact=0,
                    bar_spread=False, swap_long_bps=0.0, swap_short_bps=0.0)
    return {"full": ftmo_like, "low costs": low, "no costs": flat(0)}


def load_alpaca(ticker: str) -> pd.DataFrame:
    bars = dl.load_bars(ticker, "5m", "all")
    if bars.index[0] > pd.Timestamp("2019-01-01", tz=bars.index.tz):
        raise ValueError(f"only {bars.index[0]:%Y-%m-%d} onward: connect Alpaca (Data page) for history since 2016")
    return bars


def run(symbols=None, loader=load_alpaca, progress=print, only: str = None):
    """only: run just the strategies whose name contains this text (e.g. "ORB"; several: "skip FOMC,exit")."""
    terms = [t.strip().lower() for t in (only or "").split(",") if t.strip()]
    chosen = {k: v for k, v in STRATEGIES.items() if not terms or any(t in k.lower() for t in terms)} or STRATEGIES
    return E.run(symbols, loader=loader, progress=progress, strategy_set=chosen, costs=cost_models(),
                 groups=GROUPS, a_start=A_START, unit="candles")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    print("Loading 5-minute candles (first run downloads years of history per ETF: a few minutes each)...")
    only = None
    if "--only" in args:
        i = args.index("--only")
        only, args = args[i + 1], args[:i] + args[i + 2:]
    markets, port, groups = run([a.upper() for a in args] or None, only=only)
    if markets.empty:
        print("  No markets loaded. Are your Alpaca keys set (Data page)?")
        return
    print()
    print(E.show(markets, port, groups))
    path = dl.DATA_DIR / "edges" / "intraday_edges.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    markets.to_csv(path, index=False)
    print(f"\n  Saved per-market results in {path}")


if __name__ == "__main__":
    main()
