"""Narrative test: no look-ahead, consistent trades and outcomes (on a synthetic market)."""
import numpy as np
import pandas as pd
import pytest

from quantlab import narrative as N


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2026-01-05", periods=120)
    times = pd.timedelta_range("04:00:00", "19:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(days.values, len(times))) + np.tile(times, len(days))).tz_localize(
        "America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0012, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0003, "low": np.minimum(o, c) * 0.9997,
                         "close": c, "volume": rng.integers(100, 1000, len(idx)).astype(float)}, index=idx)


@pytest.fixture(scope="module")
def ev(market):
    return N.events(market, "15m", "4h", 2)


def test_trades_are_consistent(ev):
    assert len(ev) > 200 and ev.swept.sum() > 3
    short, long = ev[ev.side == "short"], ev[ev.side == "long"]
    assert (short.stop > short.entry).all() and (short.target < short.entry).all()
    assert (long.stop < long.entry).all() and (long.target > long.entry).all()
    assert np.allclose(abs(ev.target - ev.entry), abs(ev.stop - ev.entry))           # 1:1
    assert (ev.narrative == (ev.swept & ev.grind & ev.fast)).all()


def test_outcomes_recomputed(market, ev):
    h, l = market["high"].to_numpy(), market["low"].to_numpy()
    for _, e in ev[ev.outcome.isin(["win", "loss"])].head(40).iterrows():
        s0 = market.index.get_loc(e.time) + 1
        k = s0 + e.bars_to_outcome - 1
        if e.side == "short":
            hit_t, hit_s = l[k] <= e.target, h[k] >= e.stop
            before = slice(s0, k)
            assert not (l[before] <= e.target).any() and not (h[before] >= e.stop).any()
        else:
            hit_t, hit_s = h[k] >= e.target, l[k] <= e.stop
            before = slice(s0, k)
            assert not (h[before] >= e.target).any() and not (l[before] <= e.stop).any()
        assert (hit_t and not hit_s) if e.outcome == "win" else (hit_s and not hit_t)


def test_no_look_ahead(market, ev):
    cols = ["side", "entry", "stop", "swept", "grind", "fast", "narrative", "grind_legs"]
    sample = pd.concat([ev[ev.swept].head(4), ev.iloc[10::max(1, len(ev) // 6)]])
    for _, e in sample.iterrows():
        k = market.index.get_loc(e.time)
        cut = N.events(market.iloc[:k + 2], "15m", "4h", 2)   # the world then (+1 candle to score the outcome)
        same = cut[(cut.time == e.time) & (cut.side == e.side)]
        assert len(same) == 1, e.time
        for c in cols:
            assert same.iloc[0][c] == e[c], (e.time, c)


def test_summary(ev):
    s = N.summarize(ev.assign(time=ev.time + pd.DateOffset(years=-3)).pipe(lambda x: pd.concat([x, ev])))
    assert "6 FULL NARRATIVE" in s.index and s.loc["1 every break (baseline)", "A n"] > 0
    assert "win %" in N.show(s)


def test_fade_r_is_the_opposite_trade_after_costs():
    ev = pd.DataFrame({"time": pd.to_datetime(["2025-03-03 10:00", "2025-03-03 10:15", "2025-03-03 18:00"])
                       .tz_localize("America/New_York"), "side": ["short", "long", "short"], "risk_bp": [20.0] * 3,
                       "swept": [False] * 3, "grind": [False] * 3, "fast": [False] * 3, "narrative": [False] * 3,
                       "outcome": ["win", "loss", "timeout"], "r_timeout": [np.nan, np.nan, 0.5]})
    s = N.summarize(ev, cost_bp=1.0)
    allb = s.loc["1 every break (baseline)"]
    assert allb["B avg R"] == pytest.approx((1 - 1 + 0.5) / 3 - 0.05)
    assert allb["B fade R"] == pytest.approx((-1 + 1 - 0.5) / 3 - 0.05)
    assert s.loc["1a every break, regular hours", "B n"] == 2 and s.loc["1b every break, outside hours", "B n"] == 0
    assert s.loc["1c regular hours, breaks down", "B win %"] == 100.0
