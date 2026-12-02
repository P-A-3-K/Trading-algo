"""MiniRocket ORB test: windows end at 10:30 (no look-ahead), features are well-formed, a planted
short-term pattern is found."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from quantlab import orb_rocket as R


def market(days=30, seed=4):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2024-03-04", periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": rng.integers(100, 1000, len(idx)).astype(float)}, index=idx)


def test_windows_end_at_1030_and_are_side_adjusted():
    bars = market()
    T = pd.DataFrame({"day": pd.DatetimeIndex(["2024-03-12", "2024-03-12"]), "side": [1, -1], "gross_bp": [0, 0]})
    X, kept = R.windows(bars, T)
    assert X.shape == (2, 3, R.WINDOW) and len(kept) == 2
    np.testing.assert_allclose(X[0, 0], -X[1, 0], atol=1e-6)              # a short sees the move mirrored
    later = bars.copy()
    later.loc["2024-03-12 10:30":, ["open", "high", "low", "close"]] *= 1.05   # after the orders: changes nothing
    np.testing.assert_allclose(R.windows(later, T)[0], X, atol=1e-6)
    assert R.windows(bars, T.assign(day=pd.Timestamp("2024-03-04")))[0].shape[0] == 0   # no full window yet


def test_minirocket_features():
    X = np.random.default_rng(0).normal(size=(300, 3, R.WINDOW)).astype(np.float32)
    mr = R.MiniRocket().fit(X)
    F = mr.transform(X, chunk=128)
    assert F.shape == (300, 3 * len(R.dilations()) * 84 * len(R.QUANTILES))
    assert F.min() >= 0 and F.max() <= 1 and F.std() > 0


def test_planted_pattern_is_found():
    rng = np.random.default_rng(1)
    n = 3000
    X = rng.normal(size=(n, 3, R.WINDOW)).astype(np.float32)
    days = pd.DatetimeIndex(rng.choice(pd.bdate_range("2017-01-02", "2026-06-30"), n))
    push = X[:, 0, -6:].sum(1)                                       # momentum into the breakout, last 30 min
    T = pd.DataFrame({"ticker": rng.choice(["EWG", "QQQ", "GLD", "SPY"], n), "day": days, "side": 1,
                      "gross_bp": rng.normal(0, 30, n) + 12 * push})
    res = R.evaluate(X, T, cost_bp=2.0)
    assert res["MiniRocket (shapes)"]["auc_B"] > 0.6
    t = res["MiniRocket (shapes)"]["table"]
    assert t.loc[("B", "best 40%"), "edge bp"] > t.loc[("B", "all trades"), "edge bp"]
    ours = R.evaluate(X, T, cost_bp=2.0, markets=["EWG", "QQQ", "GLD"])
    assert "OUR" in R.show(ours, "OUR 3") and ours["simple (8 numbers)"]["auc_B"] > 0.55
