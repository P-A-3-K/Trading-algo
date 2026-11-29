"""Candle legs: colour runs, wick turning points, the 'next candle went further' rule."""
import pytest
import pandas as pd

from strategies.candle_legs import CandleLegs, candle_legs, colour_runs


def bars(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1.0
    df.index = pd.bdate_range("2026-01-05", periods=len(df))
    return df


def test_runs_and_dojis():
    b = bars([(1, 2, 0.5, 1.5), (1.5, 2.5, 1.4, 2), (2, 2.1, 1.9, 2), (2, 2.2, 1.0, 1.2), (1.2, 1.3, 0.8, 1.0)])
    assert colour_runs(b) == [(0, 2, 1), (3, 4, -1)]          # the doji (row 2) continues the green run


def test_turning_points_use_wicks_and_the_next_candle():
    b = bars([
        (10, 11, 9, 10.8),    # 0 green
        (10.8, 12, 10.5, 11.9),  # 1 green: run's highest high is on its LAST candle (12)
        (11.9, 12.5, 11, 11.2),  # 2 red: wick above 12 -> the up leg's top is HERE (12.5)
        (11.2, 11.3, 10.2, 10.4),  # 3 red: run's lowest low on its last candle (10.2)
        (10.4, 11.5, 10.0, 11.4),  # 4 green: wick below 10.2 -> the down leg's bottom is HERE (10.0)
        (11.4, 11.6, 10.9, 11.0),  # 5 red: one-candle pullback still counts
        (11.0, 13, 10.95, 12.8),   # 6 green
    ])
    t = candle_legs(b)
    assert list(zip(t["i"], t["price"], t["kind"])) == [
        (2, 12.5, "high"),    # the red candle's wick beat the last green candle's high
        (4, 10.0, "low"),     # the green candle's wick beat the last red candle's low
        (5, 11.6, "high"),    # one-candle green run; the next (red) candle reached higher
        (5, 10.9, "low"),     # ...and that red candle is its own down leg: two points on one candle
        (6, 13.0, "high"),
    ]
    assert list(t["known_i"][:2]) == [2, 4]   # a leg is known when the other colour's first candle closes


def test_highest_high_not_on_last_candle_stays_in_the_run():
    b = bars([(10, 13, 9.5, 11), (11, 12, 10.5, 11.5), (11.5, 14, 10, 10.5)])   # max on the FIRST green
    t = candle_legs(b)
    assert (t.iloc[0]["i"], t.iloc[0]["price"]) == (0, 13.0)   # the red candle's 14 doesn't move it


def test_strategy_draws_a_path():
    b = bars([(10, 11, 9, 10.8), (10.8, 11.5, 10, 10.2), (10.2, 12, 10.1, 11.8)])
    out = CandleLegs().run(b)
    assert len(out.paths) == 1 and len(out.paths[0]["points"]) == 3 and not out.marks


def test_the_candle_before_the_run_can_hold_the_turning_point():
    # SPY daily 10-16 Sep 2026: red run low, a gap-up red candle (11 Sep), a one-candle green run
    b = bars([
        (762.19, 762.58, 759.06, 760.51),   # 0 red
        (756.15, 758.23, 754.77, 755.95),   # 1 red: the red run's low
        (762.83, 764.48, 761.71, 762.40),   # 2 red (gap up): higher than the green candle after it
        (757.12, 761.63, 756.05, 759.00),   # 3 green, alone
        (758.24, 758.47, 754.28, 755.51),   # 4 red
        (757.62, 759.78, 747.74, 752.18),   # 5 red
    ])
    pts = list(zip(candle_legs(b)["i"], candle_legs(b)["kind"]))
    assert pts == [(1, "low"), (2, "high"), (5, "low")]      # the top is the red candle before the run


def test_the_path_never_goes_back_in_time():
    # the red run's low moves forward onto the green candle; the green run can't then use the candle before it
    b = bars([
        (10, 10.5, 9.0, 9.2),     # 0 red: low 9.0 on the run's last candle
        (9.2, 9.6, 8.5, 9.5),     # 1 green: lower wick 8.5 -> the down leg's bottom moves here
        (9.5, 11, 9.4, 10.8),     # 2 green
        (10.8, 10.9, 10, 10.1),   # 3 red
    ])
    idx = list(candle_legs(b)["i"])
    assert idx == sorted(idx) and idx[:2] == [1, 2]


def test_higher_timeframe_legs_land_on_the_exact_lower_candle():
    import numpy as np
    from quantlab.mtf import frame
    from strategies.candle_legs import higher_legs
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-03-02 09:30", periods=78 * 5, freq="5min", tz="America/New_York")
    idx = idx[(idx.hour * 60 + idx.minute >= 570) & (idx.hour * 60 + idx.minute < 960)]
    c = 100 + np.cumsum(rng.normal(0, 0.2, len(idx)))
    o = np.r_[c[0], c[:-1]]
    b = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1, "close": c,
                      "volume": 1.0}, index=idx)
    pts = higher_legs(b, "1h")
    htf_pts = candle_legs(frame(b, "1h")[0])
    assert len(pts) == len(htf_pts) > 3
    for (t, p), kind, hp in zip(pts, htf_pts["kind"], htf_pts["price"]):
        assert p == pytest.approx(hp)                                    # same price as the 1h leg...
        assert p == (b.loc[t, "high"] if kind == "high" else b.loc[t, "low"])   # ...on the 5m candle that made it
    assert [t for t, _ in pts] == sorted(t for t, _ in pts)
    assert higher_legs(b, "5m") is None                                  # not a higher timeframe
    out = CandleLegs(higher_tf="1h", higher_tf_2="4h").run(b)
    assert [x["color"] for x in out.paths] == ["--l2", "--l3", "--l4"]
