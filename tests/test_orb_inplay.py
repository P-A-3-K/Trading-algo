"""ORB in-play test: features use only the past, trades match the ORB strategy."""
import numpy as np
import pandas as pd
import pytest

from quantlab import orb_inplay as O


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(9)
    days = pd.bdate_range("2016-06-01", "2026-06-30")
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(days.values, len(times))) + np.tile(times, len(days))).tz_localize(
        "America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    vol = rng.integers(500, 1500, len(idx)).astype(float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0003, "low": np.minimum(o, c) * 0.9997,
                         "close": c, "volume": vol}, index=idx)


def test_features_use_only_previous_days(market):
    f = O.day_features(market)
    d = f.index[30]
    # change everything AFTER that day: its features must not move
    later = market.copy()
    later.loc[later.index.tz_convert("America/New_York").date > d.date(), ["volume"]] *= 50
    g = O.day_features(later)
    assert g.loc[d, "rel_volume"] == pytest.approx(f.loc[d, "rel_volume"])
    # and today's opening-range volume is what drives it
    today = market.copy()
    ny = today.index.tz_convert("America/New_York")
    first = (ny.date == d.date()) & (ny.hour * 60 + ny.minute < 600)
    today.loc[first, "volume"] *= 3
    assert O.day_features(today).loc[d, "rel_volume"] == pytest.approx(3 * f.loc[d, "rel_volume"])


def test_trades_and_summary(market):
    tr = O.trades(market)
    assert len(tr) > 1000 and tr.rel_volume.notna().mean() > 0.95
    assert set(tr.side) <= {1, -1} and (tr["size"] > 0).all()
    s = O.summarize(tr, cost_bp=1.0)
    assert {"all trades", "BOTH high (in play)", "relative volume: HIGH third"} <= set(s.index)
    third = [s.loc[f"relative volume: {k}", "A trades"] for k in ("low third", "middle third", "HIGH third")]
    assert abs(third[0] - third[2]) / sum(third) < 0.05                    # thirds of A are thirds
    row = s.loc["all trades"]
    assert row["A net bp"] == pytest.approx(row["A edge bp"] - 1.0)
    assert "edge bp" in O.show(s)
