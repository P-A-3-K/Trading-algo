import json

import numpy as np
import pandas as pd
import pytest

from quantlab import portfolio as pf
from quantlab import prop


def fake_leg_results(table):
    """leg_results replacement: each (ticker) -> daily returns from `table`."""
    def f(leg, history=None, costs=None):
        if leg.ticker not in table:
            raise ValueError(f"no data for {leg.ticker!r}")
        r = table[leg.ticker]
        return prop.DailyResults(r, r.clip(upper=0)), r * 0.5
    return f


@pytest.fixture()
def legs_data(monkeypatch):
    days = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0.001, 0.01, 300), index=days)
    b = pd.Series(rng.normal(0.001, 0.01, 300), index=days)
    late = pd.Series(rng.normal(0.0, 0.01, 200), index=days[100:])
    monkeypatch.setattr(pf, "leg_results", fake_leg_results({"A": a, "B": b, "LATE": late, "NEG": -a}))
    return a, b, late


def test_weights_combine_daily(legs_data):
    a, b, _ = legs_data
    res = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 0.6), pf.Leg("B", "1d", "SmaCrossover", {}, 0.4)])
    assert np.allclose(res["returns"], 0.6 * a + 0.4 * b)
    assert np.allclose(res["low"], 0.6 * a.clip(upper=0) + 0.4 * b.clip(upper=0))   # worst points added up
    assert res["days"] == 300 and res["total_weight"] == pytest.approx(1.0)
    assert sum(res["equal_risk"].values()) == pytest.approx(1.0)


def test_only_the_common_period_and_failed_legs(legs_data):
    res = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 0.5), pf.Leg("LATE", "1h", "SmaCrossover", {}, 0.5),
                  pf.Leg("NOPE", "1d", "SmaCrossover", {}, 0.5)])
    assert res["days"] == 200 and res["errors"][0]["leg"] == 2 and "no data" in res["errors"][0]["error"]
    with pytest.raises(ValueError, match="No leg"):
        pf.run([pf.Leg("NOPE", "1d", "SmaCrossover", {}, 1.0)])


def test_diversification_and_hedging(legs_data):
    a, _, _ = legs_data
    hedge = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 0.5), pf.Leg("NEG", "1d", "SmaCrossover", {}, 0.5)])
    assert hedge["corr"]["values"][0][1] == pytest.approx(-1.0)
    assert np.allclose(hedge["returns"], 0.0)                                         # perfect hedge: flat
    two = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 0.5), pf.Leg("B", "1d", "SmaCrossover", {}, 0.5)])
    one = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 1.0)])
    assert two["portfolio"]["vol"] < one["portfolio"]["vol"]                          # unrelated legs: smoother
    lev = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 2.0)])
    assert lev["portfolio"]["vol"] == pytest.approx(2 * one["portfolio"]["vol"])
    with pytest.raises(ValueError, match="weight"):
        pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, -0.5)])


def test_prop_check_on_a_portfolio(legs_data):
    res = pf.run([pf.Leg("A", "1d", "SmaCrossover", {}, 0.5), pf.Leg("B", "1d", "SmaCrossover", {}, 0.5)])
    out = prop.check(pf.prop_source(res), sims=200)
    assert out["days"] == 300 and len(out["rows"]) >= 8


def test_a_leg_can_have_its_own_cost_per_round_trip(monkeypatch):
    """2026-12-05: per-leg live costs (e.g. GER40 0.49, US100 1.30, gold 0.81 bp) on the Portfolio page."""
    from quantlab import download as dl
    from quantlab.costs import CostModel
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2024-01-02", periods=60)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    bars = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": 1.0}, index=idx)
    monkeypatch.setattr(dl, "load_bars", lambda *a, **k: bars)
    page = CostModel(spread_bps=0.0, extended_spread_bps=0.0, slippage_range=0.0, impact=0.0, bar_spread=False)
    leg = lambda cost=None: pf.Leg("QQQ", "5m", "OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0}, 1.0, cost)
    free = pf.leg_results(leg(), costs=page)[0].ret.sum()
    dear = pf.leg_results(leg(2.0), costs=page)[0].ret.sum()
    n = len(pf.strategies.get("OpeningRangeBreakout")(range_minutes=60, rr=1.0).run(bars).trades)
    sizes = sum(t.size for t in pf.strategies.get("OpeningRangeBreakout")(range_minutes=60, rr=1.0).run(bars).trades)
    assert n > 20 and abs((free - dear) / sizes * 1e4 - 2.0) < 0.15       # ~2 bp per round trip, this leg only
    assert pf.leg_costs(leg(), page) is page                              # no own cost: the page's model
    m = pf.leg_costs(leg(1.3), CostModel(swap_long_bps=3.0))
    assert m.spread_bps == 0.65 and m.slippage_range == 0 and m.swap_long_bps == 3.0   # swaps stay as on the page
    assert "cost 1.3 bp" in leg(1.3).label()


def test_legs_from_the_address_carry_the_cost():
    from quantlab.app import legs_of
    legs = legs_of({"legs": json.dumps([
        {"ticker": "EWG", "tf": "5m", "strategy": "OpeningRangeBreakout", "settings": {}, "weight": 33.5, "cost": 0.49},
        {"ticker": "QQQ", "tf": "5m", "strategy": "OpeningRangeBreakout", "settings": {}, "weight": 25.6, "cost": ""},
        {"ticker": "GLD", "tf": "5m", "strategy": "OpeningRangeBreakout", "settings": {}, "weight": 40.8}])})
    assert [L.cost_bp for L in legs] == [0.49, None, None]
    with pytest.raises(ValueError):
        legs_of({"legs": json.dumps([{"ticker": "EWG", "tf": "5m", "strategy": "OpeningRangeBreakout",
                                      "settings": {}, "weight": 50, "cost": -1}])})
