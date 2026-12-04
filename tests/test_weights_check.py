"""Weights check: per-market costs, the four weight sets, the table."""
import numpy as np
import pandas as pd

from quantlab import weights_check as W


def market(days=500, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2024-01-02", periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": 1.0}, index=idx)


def test_costs_parse_and_weight_sets(monkeypatch):
    c = W.parse_costs(["--cost", "GER40=0.5", "us100.cash=1.3"])
    assert c == {"GER40": 0.5, "US100": 1.3, "XAUUSD": W.LIVE_COSTS["XAUUSD"]}
    monkeypatch.setattr(W, "A_START", pd.Timestamp("2024-01-01"))
    monkeypatch.setattr(W, "B_START", pd.Timestamp("2025-06-01"))
    cheap = W.daily_legs({"GER40": 0.0, "US100": 0.0, "XAUUSD": 0.0}, loader=lambda t: market(seed=len(t)),
                         progress=lambda *a: None)
    dear = W.daily_legs({"GER40": 0.0, "US100": 5.0, "XAUUSD": 0.0}, loader=lambda t: market(seed=len(t)),
                        progress=lambda *a: None)
    assert dear["US100"].ret.sum() < cheap["US100"].ret.sum()          # each market pays its own cost
    assert (dear["GER40"].ret == cheap["GER40"].ret).all()
    sets = W.weight_sets(cheap)
    assert abs(sum(sets["equal risk (these costs)"].values()) - sum(W.CURRENT.values())) < 1e-9
    assert abs(sets["less US100"]["US100"] - 0.15) < 1e-12
    assert abs(sum(sets["less US100"].values()) - sum(W.CURRENT.values())) < 1e-9
    t = W.table(cheap, sims=100)
    assert len(t) == 4 and "net EUR" in W.show(t)
