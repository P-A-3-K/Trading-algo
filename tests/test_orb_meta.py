"""ORB meta-labelling: context joins correctly (side-adjusted), the filter finds a planted effect."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from quantlab import ai_dataset as AD
from quantlab import orb_meta as OM


def market(days=60, seed=4):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2026-01-05", periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0015, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": rng.integers(100, 1000, len(idx)).astype(float)}, index=idx)


def test_trades_get_their_1030_context_side_adjusted():
    bars = market()
    data = AD.build(bars)
    T = OM.trades_with_context(bars, data, 60)
    assert len(T) > 20 and T["orb_rel_range"].notna().mean() > 0.7
    row = T.dropna(subset=["with_since_open"]).iloc[5]
    ctx = data[(pd.to_datetime(pd.DatetimeIndex(data.time).tz_convert("America/New_York").date) == row.day)
               & (data.minute == 60)].iloc[0]
    assert row["with_since_open"] == pytest.approx(ctx["since_open"] * row.side)
    assert row["with_vp_prev_pos"] == pytest.approx((ctx["vp_prev_pos"] - 0.5) * row.side) or np.isnan(ctx["vp_prev_pos"])


def test_filter_finds_a_planted_effect():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2019-01-02", "2026-06-30")
    rows = []
    for t in ("AAA", "BBB", "CCC"):
        for d in days:
            x = rng.normal()
            win = rng.random() < 0.45 + 0.1 * (x > 0)                     # breakouts "with" x win more
            rows.append({"ticker": t, "time": d, "day": d, "side": rng.choice([-1, 1]), "with_x": x,
                         "noise": rng.normal(), "gross_bp": rng.normal(40, 10) if win else -rng.normal(30, 5)})
    res = OM.evaluate(pd.DataFrame(rows), cost_bp=1.0)
    tab = res["logistic"]["table"]
    assert tab.loc[("B", "best 40%"), "edge bp"] > tab.loc[("B", "all trades"), "edge bp"] + 3
    assert res["logistic"]["auc_B"] > 0.53 and res["logistic"]["weights"].index[0] == "with_x"
    assert "OUR" in OM.show(res, "OUR test")


def test_variants_drop_side_and_volume_readings():
    T = pd.DataFrame(columns=["time", "day", "gross_bp", "ticker", "side", "with_since_open", "with_vp_prev_pos",
                              "vp_density", "orb_rel_volume", "rel_volume", "orb_rel_range", "p_logistic"])
    assert "side" in OM.inputs(T) and "p_logistic" not in OM.inputs(T)
    assert "side" not in OM.inputs(T, ("side",))
    assert OM.inputs(T, ("side", "volume")) == ["with_since_open", "orb_rel_range"]
