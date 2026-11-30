"""Volume profile: value area arithmetic, volume spreading, no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from strategies.volume_profile import Profiles, VolumeProfile, nice_bin, profile_table, value_area


def test_value_area_expands_from_poc_to_the_heavier_side():
    vol = np.array([1, 2, 10, 30, 8, 1, 0.0])
    poc, lo, hi = value_area(vol, 0.70)
    assert poc == 3 and (lo, hi) == (2, 3)                   # 30 + 10 = 40 of 52 = 77% >= 70%
    poc, lo, hi = value_area(vol, 0.90)
    assert (lo, hi) == (2, 4)                                # then 8 (heavier than 2): 48/52 = 92%
    assert nice_bin(0.3) == 0.5 and nice_bin(0.12) == 0.2 and nice_bin(0.021) == 0.025


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2026-01-05", periods=30)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(days.values, len(times))) + np.tile(times, len(days))).tz_localize(
        "America/New_York")
    c = 100 + np.cumsum(rng.normal(0, 0.1, len(idx)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.05, "low": np.minimum(o, c) - 0.05,
                         "close": c, "volume": rng.integers(100, 1000, len(idx)).astype(float)}, index=idx)


def test_volume_is_conserved_per_session(bars):
    P = Profiles(bars)
    day_vol = bars.groupby(bars.index.date)["volume"].sum().to_numpy()
    assert np.allclose(P.matrix.sum(axis=1), day_vol)


def test_levels_and_positions(bars):
    t = profile_table(bars, composite_days=5)
    first_day = bars.index[0].date()
    assert t.loc[t.index.date == first_day, "prev_poc"].isna().all()      # no yesterday on day 1
    d = t.dropna(subset=["prev_poc"])
    assert (d.prev_val <= d.prev_poc).all() and (d.prev_poc <= d.prev_vah).all()
    inside = (d.prev_position >= 0) & (d.prev_position <= 1)
    assert inside.any() and (~inside).any()
    assert t["dev_poc"].notna().mean() > 0.95 and (t["density"].dropna() >= 0).all()


def test_no_look_ahead(bars):
    full = profile_table(bars)
    for i in range(400, len(bars), 311):
        cut = profile_table(bars.iloc[:i + 1])
        for c in ("prev_poc", "prev_vah", "comp_poc", "comp_val", "dev_poc", "density"):
            a, b = cut[c].iloc[-1], full[c].iloc[i]
            assert (a == pytest.approx(b)) or (np.isnan(a) and np.isnan(b)), (i, c)


def test_drawing(bars):
    out = VolumeProfile(profile_days=3).run(bars)
    colors = {b["color"] for b in out.boxes}
    assert {"--l2", "--l1"} <= colors and all(b["alpha"] == 0.35 for b in out.boxes)
    assert [p.name for p in out.plots] == ["Yesterday POC", "Yesterday VAH", "Yesterday VAL"]
