"""ORB limit-entry test: the stop variant equals the robot's ORB; limit fills follow the rules."""
import numpy as np
import pandas as pd
import pytest

from quantlab import orb_limit as L
from quantlab import strategies


def market(days=80, seed=5):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2024-01-02", periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0012, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": 1.0}, index=idx)


def one_day(rows_after):
    """A flat 9:30-10:30 range of 99.9-100.1, then the given candles (open, high, low, close)."""
    idx = pd.date_range("2024-03-04 09:30", periods=78, freq="5min", tz="America/New_York")
    flat = [(100.0, 100.1, 99.9, 100.0)] * 12
    rest = list(rows_after) + [rows_after[-1]] * (78 - 12 - len(rows_after))
    return pd.DataFrame([dict(open=o, high=h, low=l, close=c, volume=1.0) for o, h, l, c in flat + rest], index=idx)


def test_stop_variant_matches_the_robot():
    bars = market()
    robot = strategies.get("OpeningRangeBreakout")(range_minutes=60, rr=1.0, skip_fomc=True).run(bars).trades
    T = L.trades(bars.loc["2017":])
    mine = T[(T.variant == "stop") & T.filled].reset_index(drop=True)
    assert len(mine) == len(robot) > 40
    for x, (_, y) in zip(robot, mine.iterrows()):
        assert x.side == y.side
        assert x.entry_price == pytest.approx(y.entry) and x.exit_price == pytest.approx(y.exit)


def test_limit_fills_on_retest_and_hybrid_chases():
    # breaks up at 10:30 and runs away: no retest -> retest variant has no trade; hybrid buys at 10:50's open
    run = [(100.05, 100.3, 100.05, 100.25)] + [(100.3, 100.45, 100.28, 100.4)] * 3 + [(100.5, 100.6, 100.45, 100.55)]
    T = L.trades(one_day(run))
    v = T.set_index("variant")
    assert v.loc["stop", "filled"] and v.loc["stop", "entry"] == pytest.approx(100.1)
    assert not v.loc["retest to 12:00", "filled"] and not v.loc["stop", "retested 15m"]
    assert v.loc["hybrid 15m", "kind"] == "market" and v.loc["hybrid 15m", "entry"] == pytest.approx(100.5)
    # breaks up, then dips back through 100.1 at 10:40: the limit fills at 100.1 (cheaper costs)
    dip = [(100.05, 100.25, 100.05, 100.2), (100.2, 100.22, 100.15, 100.18), (100.18, 100.19, 100.05, 100.12),
           (100.12, 100.3, 100.1, 100.28)]
    T = L.trades(one_day(dip)).set_index("variant")
    for v in ("hybrid 15m", "retest to 12:00"):
        assert T.loc[v, "kind"] == "limit" and T.loc[v, "entry"] == pytest.approx(100.1)
    assert T.loc["stop", "retested 15m"]
    net = L.net_bp(T.reset_index(), cost=2.0, saving=0.8)
    assert list(T["gross_bp"].to_numpy() - net.to_numpy()) == pytest.approx([2.0, 1.2, 1.2])


def test_break_candle_closing_back_fills_and_stop_is_cautious():
    # the break candle itself closes back below the edge: the limit fills there; same candle doesn't reach the stop
    T = L.trades(one_day([(100.05, 100.25, 100.0, 100.05), (100.05, 100.4, 100.0, 100.35)])).set_index("variant")
    assert T.loc["retest to 12:00", "entry"] == pytest.approx(100.1)
    # a fill candle that also touches the stop counts as stopped
    T = L.trades(one_day([(100.05, 100.25, 99.85, 99.9), (99.9, 100.0, 99.8, 99.85)])).set_index("variant")
    assert T.loc["retest to 12:00", "why"] == "stop" and T.loc["stop", "why"] == "stop"


def test_summary_tables():
    T = L.trades(market())
    T["period"] = np.where(np.arange(len(T)) % 2, "A", "B")        # tiny sample: just check the tables build
    s = L.summary(T, 1.9, 0.85)
    assert set(s.index.get_level_values(0)) == set(L.VARIANTS)
    assert L.adverse(T).shape[0] == 4 and "hybrid" in L.show(s)
