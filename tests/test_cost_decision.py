import numpy as np
import pandas as pd

from quantlab import cost_decision as CD
from quantlab import strategies
from quantlab.backtest import simulate


def market(days=120, seed=7):
    d = pd.bdate_range("2024-01-02", periods=days)
    idx = pd.DatetimeIndex([t for x in d for t in pd.date_range(f"{x.date()} 09:30", periods=78, freq="5min",
                                                               tz="America/New_York")])
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995,
                         "close": c, "volume": 1.0}, index=idx)


def test_round_trip_cost_levels_charge_what_they_say():
    bars = market()
    out = strategies.get(CD.ORB[0])(**CD.ORB[1]).run(bars)
    levels = CD.cost_levels()
    free = simulate(bars, out, costs=levels["0.5 bp per round trip"].prepare(bars)).returns.sum()
    dear = simulate(bars, out, costs=levels["2.5 bp per round trip"].prepare(bars)).returns.sum()
    per_trade = (free - dear) / sum(t.size for t in out.trades) * 1e4     # bp of the position per trade
    assert abs(per_trade - 2.0) < 0.1


def test_table_runs_and_costs_hurt():
    t = CD.table(loader=lambda s: market(seed=len(s) + 3), sims=200, progress=lambda *a: None)
    assert len(t) == 1 + len(CD.ROUND_TRIP_BP)
    rt = t.drop(index=t.index[0])
    assert (rt["return/yr 1x"].diff().dropna() < 0).all()                # dearer -> less return
    assert "2.5" in CD.show(t)
