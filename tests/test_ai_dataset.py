"""AI dataset: targets are right, inputs use no future data, the scan finds a planted signal."""
import numpy as np
import pandas as pd
import pytest

from quantlab import ai_dataset as A


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(12)
    days = pd.bdate_range("2026-01-05", periods=45)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(days.values, len(times))) + np.tile(times, len(days))).tz_localize(
        "America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0015, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": rng.integers(100, 1000, len(idx)).astype(float)}, index=idx)


@pytest.fixture(scope="module")
def data(market):
    return A.build(market)


def test_decision_moments_and_targets(market, data):
    assert len(data) > 300 and set(data.outcome) <= {"up", "down", "unclear", "timeout"}
    mins = set(data["minute"])
    assert min(mins) == 15 and max(mins) == 360 and all(m % 15 == 0 for m in mins)   # 9:45 ... 15:30
    h, l, c = (market[k].to_numpy() for k in ("high", "low", "close"))
    for _, r in data[data.outcome.isin(["up", "down"])].head(30).iterrows():
        e = market.index.get_loc(r.time)
        X = r.step_bp / 1e4 * c[e]
        day = market.index[e].date()
        later = [j for j in range(e + 1, len(market)) if market.index[j].date() == day]
        first = next(j for j in later if h[j] >= c[e] + X - 1e-9 or l[j] <= c[e] - X + 1e-9)
        assert (h[first] >= c[e] + X - 1e-9) == (r.outcome == "up")


def test_inputs_use_no_future_data(market, data):
    inputs = [c for c in data.columns if c not in A.TARGET_COLS]
    sample = data.iloc[60::max(1, len(data) // 7)]
    for _, r in sample.iterrows():
        k = market.index.get_loc(r.time)
        cut = A.build(market.iloc[:k + 1])
        same = cut[cut.time == r.time]
        assert len(same) == 1, r.time
        for col in inputs:
            x, y = same.iloc[0][col], r[col]
            assert (x == y) or (pd.isna(x) and pd.isna(y)) or (isinstance(x, float) and abs(x - y) < 1e-9), \
                (r.time, col, x, y)


def test_scan_finds_a_planted_signal(data):
    D = pd.concat([data.assign(time=data.time - pd.DateOffset(years=3)), data], ignore_index=True)
    D = D[D.outcome.isin(["up", "down"])].copy()
    D["planted"] = np.where(D.outcome == "up", 1.0, 0.0) + np.random.default_rng(0).normal(0, 0.8, len(D))
    s = A.scan(D, top=5)
    assert s.index[0] == "planted" and s.loc["planted", "agree"] and s.loc["planted", "A spread"] > 20
    assert "baseline" in A.show_scan(s)
