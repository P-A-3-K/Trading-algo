"""ORB narrative ranking: no look-ahead in the score, same average risk, a planted effect is found."""
import numpy as np
import pandas as pd

from quantlab import orb_narrative as N


def market(days=420, seed=4, drift=0.0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2016-06-01", periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.0012, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": 1.0}, index=idx)


def test_daily_bars_and_score_use_only_the_past():
    daily = N.daily_bars(market())
    assert len(daily) == 420 and daily.index[0] == pd.Timestamp("2016-06-01")
    full = N.narrative(daily)
    cut = N.narrative(daily.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], cut)              # later days change nothing earlier
    s = full["score"].dropna()
    assert len(s) > 300 and s.between(-1, 1).all()


def test_trades_are_labelled_and_tilt_keeps_average_size():
    bars = market()
    T = N.label(N.trades(bars), N.narrative(N.daily_bars(bars)))
    assert len(T) > 100 and set(T["alignment"]) <= {"with", "neutral", "against"}
    m = N.tilt(T)
    assert abs(m[T["period"] == "A"].mean() - 1) < 1e-9
    assert m[T["alignment"] == "with"].min() > m[T["alignment"] == "against"].max()


def test_planted_effect_is_found_and_sizing_helps():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2017-01-02", "2026-06-30")
    T = pd.DataFrame({"day": days, "side": rng.choice([1, -1], len(days)), "size": 1.0})
    T["score"] = rng.choice([-1.0, 0.0, 1.0], len(days))
    T["gross_bp"] = rng.normal(2.0, 40, len(days)) + 12 * T["score"] * T["side"]     # aligned trades earn more
    T["align"] = T["score"] * T["side"]
    T["alignment"] = np.select([T["align"] >= 0.5, T["align"] <= -0.5], ["with", "against"], "neutral")
    T["period"] = np.where(T["day"] >= N.B_START, "B", "A")
    s = N.by_alignment(T)
    assert s.loc["with", "A edge bp"] > s.loc["against", "A edge bp"] + 15
    p = N.compare({"X": T}, cost_bp=2.0)
    assert p.loc["narrative sizing 1.5/1/0.5", "sharpe A"] > p.loc["robot (same size)", "sharpe A"]
    assert "with" in N.show_align(s) and "%" in N.show_port(p)
