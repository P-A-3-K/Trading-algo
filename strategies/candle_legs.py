"""Candle legs: the chart split into up and down legs by candle colour, turning points on the wicks.

The rules (as a trader draws the path by hand):
  * A run of green candles (close above open) is an UP leg; a run of red candles is a DOWN leg.
    A single candle is a run. Every run counts, even a one-candle pullback.
  * Up leg: its turning point is the highest high of the run. If that highest high is on the
    LAST green candle and the first red candle after it has a higher high, the turning point is
    that red candle's high instead.
  * Down leg: the lowest low of the run; if it's on the last red candle and the first green
    candle after has a lower low, that green candle's low.
  * Doji candles (open = close) continue the current run.
  * Real time: a leg is known to be over when the first candle of the other colour closes.
This draws only: it never trades.
"""
import numpy as np
import pandas as pd

from quantlab.strategy import Param, Strategy


def colour_runs(bars: pd.DataFrame) -> list:
    """[(first candle, last candle, +1 up / -1 down)]; doji candles join the run they're in."""
    o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    sign = np.sign(c - o)
    nz = np.flatnonzero(sign)
    if not len(nz):
        return []
    sign[:nz[0]] = sign[nz[0]]                       # leading dojis: the first coloured candle's colour
    for i in range(1, len(sign)):                    # dojis continue the current run
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    cut = np.flatnonzero(np.diff(sign)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut - 1, len(sign) - 1]
    return [(int(s), int(e), int(sign[s])) for s, e in zip(starts, ends)]


def candle_legs(bars: pd.DataFrame) -> pd.DataFrame:
    """The turning points: candle index, time, price, 'high'/'low', the run, and when it was known."""
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    n, rows = len(bars), []
    for s, e, sg in colour_runs(bars):
        if sg > 0:
            seg = h[s:e + 1]
            i = s + int(np.argmax(seg))
            top = seg.max()
            if h[e] == top and e + 1 < n and h[e + 1] > top:   # the first red candle reached higher
                i = e + 1
            rows.append({"i": i, "price": h[i], "kind": "high", "run_start": s, "run_end": e})
        else:
            seg = l[s:e + 1]
            i = s + int(np.argmin(seg))
            bottom = seg.min()
            if l[e] == bottom and e + 1 < n and l[e + 1] < bottom:   # the first green candle went lower
                i = e + 1
            rows.append({"i": i, "price": l[i], "kind": "low", "run_start": s, "run_end": e})
    t = pd.DataFrame(rows, columns=["i", "price", "kind", "run_start", "run_end"])
    t["time"] = bars.index[t["i"].to_numpy()] if len(t) else []
    t["known_i"] = np.minimum(t["run_end"] + 1, n - 1) if len(t) else []   # the next candle's close
    return t


class CandleLegs(Strategy):
    name = "Candle legs (colour runs)"
    description = ("Splits the chart into up and down legs by candle colour (green runs up, red runs down) "
                   "and joins their turning points on the wicks. Draws only, no trades.")
    params = {
        "show_points": Param(False, label="Mark the turning points",
                             help="Small dots on each turning point, besides the line."),
    }
    guide = """
## In short
Reads the chart the way you trace it by hand: each **run of green candles** is an up leg and each
**run of red candles** a down leg (one candle can be a run). The path joins the legs' turning
points, placed on the **wicks**.

## The rules
- **Up leg**: the highest high of the green run. If it's on the last green candle and the first red candle after it has a higher high, that red candle's high.
- **Down leg**: the lowest low of the red run. If it's on the last red candle and the first green candle after it has a lower low, that green candle's low.
- Every run counts, including one-candle pullbacks. Doji candles (open = close) continue the current run.

## Watch out
- In real time a leg is only known to be over when the first candle of the other colour closes.
- Compare it with your own path: draw yours with **✎ Draw** in another colour on the same chart.
"""

    def compute(self, bars):
        t = candle_legs(bars)
        self.path("Candle legs", list(zip(t["time"], t["price"])))
        if self.show_points:
            for r in t.itertuples():
                self.mark(r.time, r.price, r.kind, 1)
        return pd.Series(0.0, index=bars.index)
