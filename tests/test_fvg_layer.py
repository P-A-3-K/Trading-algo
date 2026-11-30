"""FVG layer: detection, fill tracking, readings, no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from strategies.fvg_layer import FvgLayer, find_gaps, fvg_table


def bars(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1.0
    df.index = pd.bdate_range("2026-01-05", periods=len(df))
    return df


# a calm start (for ATR), then a bullish gap: candle 1 high 101, candle 3 low 103 -> gap 101-103
CALM = [(100, 100.5, 99.5, 100)] * 15
ROWS = CALM + [
    (100, 101, 99.8, 100.8),    # 15: candle 1 (high 101)
    (100.8, 104, 100.7, 103.8),  # 16: candle 2, the fast move
    (103.8, 105, 103, 104.5),    # 17: candle 3 (low 103): gap 101..103, known here
    (104.5, 104.8, 102, 102.4),  # 18: back into the gap: fill 50%
    (102.4, 104, 102.2, 103.5),  # 19
    (103.5, 103.6, 100.5, 101),  # 20: through 101: filled
]


def test_detects_and_fills_a_bullish_gap():
    g = find_gaps(bars(ROWS), min_size=0.25)
    row = g[g.side == 1].iloc[0]
    assert (row.i, row.top, row.bottom, row.filled_i) == (17, 103.0, 101.0, 20)


def test_readings_follow_the_gap():
    t = fvg_table(bars(ROWS), min_size=0.25)
    assert t["new_gap"].iloc[17] == 1 and t["bull_fill"].iloc[17] == 0
    assert t["bull_fill"].iloc[18] == pytest.approx(50.0)          # low 102 = halfway into 101..103
    assert t["inside_bull"].iloc[18] and t["bull_dist"].iloc[18] == 0
    assert np.isnan(t["bull_fill"].iloc[20])                        # filled: no open bullish gap left
    assert t["bull_age"].iloc[19] == 2


def test_small_gaps_are_ignored():
    assert len(find_gaps(bars(ROWS), min_size=5.0)) == 0


def test_no_look_ahead():
    rng = np.random.default_rng(8)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
    o = np.r_[c[0], c[:-1]]
    b = bars(list(zip(o, np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996, c)))
    full = fvg_table(b)
    assert full["new_gap"].abs().sum() > 10
    for i in range(50, 600, 53):
        cut = fvg_table(b.iloc[:i + 1])
        for col in ("bull_dist", "bull_fill", "bear_dist", "bear_age", "open_near", "inside_bear"):
            x, y = cut[col].iloc[-1], full[col].iloc[i]
            assert (x == y) or (isinstance(x, float) and np.isnan(x) and np.isnan(y)), (i, col)


def test_drawing():
    out = FvgLayer().run(bars(ROWS))
    box = [x for x in out.boxes if x["color"] == "--up"][0]
    assert (box["top"], box["bottom"]) == (103.0, 101.0)
    assert box["start"] == bars(ROWS).index[15] and box["end"] == bars(ROWS).index[20]
