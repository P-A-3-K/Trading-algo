"""Candle legs: the chart split into up and down legs by candle colour, turning points on the wicks.

The rules (as a trader draws the path by hand):
  * A run of green candles (close above open) is an UP leg; a run of red candles is a DOWN leg.
    A single candle is a run. Every run counts, even a one-candle pullback.
  * Up leg: its turning point is the highest high of the run. If that highest high is on the
    LAST green candle and the first red candle after it has a higher high, the turning point is
    that red candle's high instead. Likewise if it's on the FIRST green candle and the last red
    candle before the run is higher (unless that candle holds the previous turning point).
  * Down leg: the lowest low of the run; the mirror image (the green candle after or before).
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
    """The turning points: candle index, time, price, 'high'/'low', the run, and when it was known.

    Up leg = the highest high of its green run, extended by one candle on either side:
      * after: if that high is on the run's LAST candle and the next (red) candle is higher, there;
      * before: if it's on the run's FIRST candle and the candle before (the last red one) is higher,
        there, unless that candle already holds the previous turning point (the path only moves forward).
    Down legs: the mirror image with lows."""
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    n, rows, prev = len(bars), [], -1
    for s, e, sg in colour_runs(bars):
        v = h if sg > 0 else -l                       # work on "higher is more extreme"
        seg = v[s:e + 1]
        j = s + int(np.argmax(seg))
        i, best = j, v[j]
        if j == e and e + 1 < n and v[e + 1] > best:            # the next candle went further
            i, best = e + 1, v[e + 1]
        # the candle before went further, unless it already holds the previous turning point
        if j == s and s - 1 >= 0 and s - 1 > prev and v[s - 1] > best:
            i, best = s - 1, v[s - 1]
        i = max(i, prev)                                         # never behind the previous point
        rows.append({"i": i, "price": h[i] if sg > 0 else l[i], "kind": "high" if sg > 0 else "low",
                     "run_start": s, "run_end": e})
        prev = i
    t = pd.DataFrame(rows, columns=["i", "price", "kind", "run_start", "run_end"])
    t["time"] = bars.index[t["i"].to_numpy()] if len(t) else []
    t["known_i"] = np.minimum(t["run_end"] + 1, n - 1) if len(t) else []   # the next candle's close
    return t


def higher_legs(bars: pd.DataFrame, tf: str):
    """Legs of a higher timeframe, with each turning point placed on the chart's own candle where
    that high/low actually happened. None if `tf` isn't higher than the chart's timeframe."""
    from quantlab.mtf import frame
    htf, bin_of_bar, _ = frame(bars, tf)
    if len(htf) >= len(bars) or len(htf) < 2:
        return None
    t = candle_legs(htf)
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    pts, prev = [], 0
    for r in t.itertuples():
        a = int(np.searchsorted(bin_of_bar, r.i, side="left"))
        b = int(np.searchsorted(bin_of_bar, r.i, side="right"))
        if b <= a:
            continue
        j = a + int(np.argmax(h[a:b]) if r.kind == "high" else np.argmin(l[a:b]))
        j = max(j, prev)                                  # keep the path moving forward in time
        pts.append((bars.index[j], float(h[j] if r.kind == "high" else l[j])))
        prev = j
    return pts


HIGHER = ("none", "15m", "30m", "1h", "4h", "1d")


class CandleLegs(Strategy):
    name = "Candle legs (colour runs)"
    description = ("Splits the chart into up and down legs by candle colour (green runs up, red runs down) "
                   "and joins their turning points on the wicks. Draws only, no trades.")
    params = {
        "higher_tf": Param("none", choices=HIGHER, label="Also show legs of",
                           help="A higher timeframe's legs on this chart (purple, thicker), each turning point on "
                                "the candle where that high/low really happened. E.g. 4h legs on a 5m chart."),
        "higher_tf_2": Param("none", choices=HIGHER, label="...and of",
                             help="A second higher timeframe (teal, thickest)."),
        "own_legs": Param(True, label="Show this chart's own legs",
                          help="No: show only the higher timeframes' legs."),
        "show_points": Param(False, label="Mark the turning points",
                             help="Small dots on each turning point, besides the line."),
    }
    guide = """
## In short
Reads the chart the way you trace it by hand: each **run of green candles** is an up leg and each
**run of red candles** a down leg (one candle can be a run). The path joins the legs' turning
points, placed on the **wicks**.

## The rules
- **Up leg**: the highest high of the green run. If it's on the last green candle and the first red candle after it has a higher high, that red candle's high. If it's on the first green candle and the red candle just before the run is higher, that one (unless that candle already holds the previous turning point).
- **Down leg**: the mirror image with lows: the lowest low of the red run, or the green candle just after or just before it if that went lower.
- Every run counts, including one-candle pullbacks. Doji candles (open = close) continue the current run.

## Higher timeframes on this chart
- *Also show legs of*: e.g. on a 5m chart pick 1h or 4h. Those legs are worked out on the higher timeframe's own candles and drawn in purple (and teal for the second one), thicker, with each turning point on the exact candle where that high or low happened.
- Lets you see how one big leg is built from many small ones.

## Watch out
- In real time a leg is only known to be over when the first candle of the other colour closes. The last higher-timeframe candle may still be forming.
- Compare it with your own path: draw yours with **✎ Draw** in another colour on the same chart.
"""

    def compute(self, bars):
        t = candle_legs(bars)
        if self.own_legs:
            self.path("Candle legs", list(zip(t["time"], t["price"])), color="--l2", width=2)
        for tf, color, width in ((self.higher_tf, "--l3", 3), (self.higher_tf_2, "--l4", 4)):
            if tf != "none" and isinstance(bars.index, pd.DatetimeIndex):
                pts = higher_legs(bars, tf)
                if pts:
                    self.path(f"Candle legs {tf}", pts, color=color, width=width)
        if self.show_points:
            for r in t.itertuples():
                self.mark(r.time, r.price, r.kind, 1)
        return pd.Series(0.0, index=bars.index)
