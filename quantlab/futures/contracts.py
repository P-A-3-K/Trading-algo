"""Futures contracts used by the futures track: specs and the real cost of a round trip.

Cost per round trip, in bp of the position = (spread + slippage, in ticks) x tick / price
                                            + commission and fees per contract / contract value.
Default 2.5 ticks: 1 tick of spread (half in, half out), 1 tick of slippage on the stop-order entry,
0.5 tick on average on the exit (take-profit limit orders: none; stops and the end-of-day close: ~1).
Topstep's all-in round-turn fees (help.topstep.com, "TopstepX Commissions & Fees", Dec 2026):
MNQ $1.22, MGC $1.92, MES $1.22, NQ $3.78, GC $4.32.
"""
import warnings
from dataclasses import dataclass

from .. import download as dl


@dataclass
class Contract:
    symbol: str
    name: str
    etf: str                 # the 5-minute stand-in for the backtest (Alpaca, since 2016)
    level_ticker: str        # Yahoo ticker for today's price level
    level: float             # fallback price level (2026-12-02)
    multiplier: float        # currency per point
    tick: float              # points
    commission: float        # per contract, round trip, all fees
    slip_ticks: float = 2.5

    def notional(self, level: float) -> float:
        return self.multiplier * level

    def round_trip_bp(self, level: float) -> float:
        return (self.slip_ticks * self.tick / level + self.commission / self.notional(level)) * 1e4


TOPSTEP = {
    "MNQ": Contract("MNQ", "Micro Nasdaq 100 (CME)", "QQQ", "^NDX", 27369.0, 2.0, 0.25, 1.22),
    "MGC": Contract("MGC", "Micro gold (COMEX)", "GLD", "GC=F", 3673.0, 10.0, 0.10, 1.92),
}


def price_levels(contracts: dict, loader=None) -> dict:
    """Today's price level per contract (Yahoo daily close), falling back to the built-in level."""
    out = {}
    for k, c in contracts.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bars = (loader or (lambda t: dl.load_bars(t, "1d")))(c.level_ticker)
            out[k] = float(bars["close"].dropna().iloc[-1])
        except Exception:
            out[k] = c.level
    return out


def flat_cost(rt_bp: float):
    """A cost model that charges exactly rt_bp per round trip (half on each fill), nothing else."""
    from ..costs import CostModel
    return CostModel(spread_bps=rt_bp / 2, extended_spread_bps=rt_bp / 2, slippage_range=0.0, impact=0.0,
                     bar_spread=False, swap_long_bps=0.0, swap_short_bps=0.0)
