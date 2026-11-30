"""Market regime: states from confirmed major swings only, boxes, no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from strategies.market_regime import MarketRegime, major_swings, regime_table, segments


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(4)
    n = 900
    drift = np.r_[np.full(300, 0.004), np.zeros(300), np.full(300, -0.004)]   # up, sideways, down
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n) + drift))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.003, "low": np.minimum(o, c) * 0.997,
                         "close": c, "volume": 1.0}, index=pd.bdate_range("2020-01-01", periods=n))


def test_states_follow_the_market(bars):
    rt = regime_table(bars)
    share = lambda part, st: (rt["state"].iloc[part] == st).mean()
    assert share(slice(60, 300), "up") > 0.5 and share(slice(660, 900), "down") > 0.5
    assert share(slice(60, 300), "down") < 0.1 and share(slice(660, 900), "up") < 0.1
    r = rt[rt.state == "range"]
    assert len(r) and (r.box_top > r.box_bottom).all() and r.box_position.between(0, 1).all()


def test_major_swings_alternate_and_are_big(bars):
    m = major_swings(bars, 1.5)
    assert (m["kind"].to_numpy()[1:] != m["kind"].to_numpy()[:-1]).all()
    assert (m["confirmed_i"].to_numpy() > m["i"].to_numpy()).all()


def test_no_look_ahead(bars):
    full = regime_table(bars)
    for i in range(150, 900, 37):
        cut = regime_table(bars.iloc[:i + 1])
        assert cut["state"].iloc[-1] == full["state"].iloc[i], i
        a, b = cut["box_top"].iloc[-1], full["box_top"].iloc[i]
        assert (a == b) or (np.isnan(a) and np.isnan(b))


def test_segments_and_drawing(bars):
    assert segments(np.array(["up"] * 3 + ["unclear"] * 2 + ["range"] * 6), 4) == [(5, 10, "range")]
    out = MarketRegime().run(bars)
    assert out.boxes and {b["color"] for b in out.boxes} <= {"--up", "--down", "--l1"}
    assert all(b["top"] >= b["bottom"] for b in out.boxes) and len(out.plots) == 3
    intraday = bars.copy()
    intraday.index = pd.date_range("2026-01-05 09:30", periods=len(bars), freq="5min", tz="America/New_York")
    assert MarketRegime(read_from="1h").run(intraday).boxes is not None
