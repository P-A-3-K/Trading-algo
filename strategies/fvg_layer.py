"""Fair value gaps as a READING of the chart: open gaps, how far, how big, how filled.

Detection (known when the 3rd candle closes):
  * Bullish FVG: candle 1's high is BELOW candle 3's low; the gap runs from candle 1's high
    (bottom) to candle 3's low (top). Bearish: the mirror image (candle 1's low above candle 3's high).
  * Only gaps of at least `min_size` x ATR(14) count (tiny gaps are noise).
Life of a gap, checked on every LATER candle:
  * fill % = how deep price has come back into it (0 = untouched, 50 = halfway, the
    "consequent encroachment"); filled = price traded all the way through: the gap is closed.
fvg_table() gives per candle, using only what was known then (no look-ahead): the nearest open
bullish gap at/below price and the nearest open bearish gap at/above price (distance and size in
ATR, age in candles, fill %), whether price is inside a gap, how many open gaps are within 3 ATR,
and whether a new gap formed on this candle. This draws only: it never trades.
"""
import numpy as np
import pandas as pd

from quantlab.strategy import Param, Strategy

TIMEFRAMES = ("chart", "15m", "30m", "1h", "4h", "1d")


def _atr(bars: pd.DataFrame, n: int = 14) -> np.ndarray:
    h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - prev), abs(l - prev)))
    return pd.Series(tr).rolling(n, min_periods=3).mean().to_numpy()


def find_gaps(bars: pd.DataFrame, min_size: float = 0.25) -> pd.DataFrame:
    """Every gap: the candle it's known at (i = candle 3), side (+1 bullish / -1 bearish), top, bottom,
    and the candle where it was filled (None if still open)."""
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    atr = _atr(bars)
    n = len(bars)
    rows = []
    if n < 3:
        return pd.DataFrame(columns=["i", "side", "top", "bottom", "filled_i"])
    i = np.arange(2, n)
    bull = l[i] > h[i - 2]
    bear = h[i] < l[i - 2]
    size_ok = lambda top, bot: (top - bot) >= min_size * np.nan_to_num(atr[i], nan=np.inf)
    for side, mask, top, bot in ((1, bull, l[i], h[i - 2]), (-1, bear, l[i - 2], h[i])):
        sel = mask & size_ok(top, bot)
        for k in np.flatnonzero(sel):
            rows.append((int(i[k]), side, float(top[k]), float(bot[k])))
    rows.sort()
    out = []
    # filled: the first later candle that trades all the way through
    for gi, side, top, bot in rows:
        later_l, later_h = l[gi + 1:], h[gi + 1:]
        hit = np.flatnonzero(later_l <= bot) if side > 0 else np.flatnonzero(later_h >= top)
        out.append((gi, side, top, bot, int(gi + 1 + hit[0]) if len(hit) else None))
    return pd.DataFrame(out, columns=["i", "side", "top", "bottom", "filled_i"])


def fvg_table(bars: pd.DataFrame, min_size: float = 0.25, near_atr: float = 3.0) -> pd.DataFrame:
    """Per candle: nearest open bullish gap (at/below price) and bearish gap (at/above), inside flags,
    open gaps nearby, new gap formed. All from gaps known by that candle and fills up to it."""
    n = len(bars)
    g = find_gaps(bars, min_size)
    h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    atr = _atr(bars)
    cols = {k: np.full(n, np.nan) for k in ("bull_dist", "bull_size", "bull_age", "bull_fill",
                                             "bear_dist", "bear_size", "bear_age", "bear_fill")}
    inside_bull, inside_bear = np.zeros(n, bool), np.zeros(n, bool)
    near = np.zeros(n, int)
    new = np.zeros(n, int)
    if len(g):
        new[g["i"].to_numpy()] = g["side"].to_numpy()
    gi_arr = g["i"].to_numpy() if len(g) else np.array([], int)
    active = []                        # [i, side, top, bottom, deepest fill price so far]
    nxt = 0
    for t in range(n):
        # fills from THIS candle apply to gaps known before it
        keep = []
        for a in active:
            i0, side, top, bot, deep = a
            if side > 0:
                deep = min(deep, l[t])
                if deep <= bot:
                    continue           # filled: closed
            else:
                deep = max(deep, h[t])
                if deep >= top:
                    continue
            a[4] = deep
            keep.append(a)
        active = keep
        while nxt < len(gi_arr) and gi_arr[nxt] == t:      # gaps known at this candle's close
            r = g.iloc[nxt]
            active.append([t, int(r.side), r.top, r.bottom, r.top if r.side > 0 else r.bottom])
            nxt += 1
        a_t = atr[t] if atr[t] == atr[t] and atr[t] > 0 else np.nan
        best_b, best_s = None, None
        for i0, side, top, bot, deep in active:
            if side > 0 and bot <= c[t]:                   # bullish gap at/below price
                d = max(0.0, c[t] - top)
                if best_b is None or d < best_b[0]:
                    best_b = (d, i0, top, bot, deep)
            if side < 0 and top >= c[t]:                   # bearish gap at/above price
                d = max(0.0, bot - c[t])
                if best_s is None or d < best_s[0]:
                    best_s = (d, i0, top, bot, deep)
            mid_dist = 0.0 if bot <= c[t] <= top else min(abs(c[t] - top), abs(c[t] - bot))
            if a_t == a_t and mid_dist <= near_atr * a_t:
                near[t] += 1
            if bot <= c[t] <= top:
                if side > 0:
                    inside_bull[t] = True
                else:
                    inside_bear[t] = True
        for best, p in ((best_b, "bull"), (best_s, "bear")):
            if best is None:
                continue
            d, i0, top, bot, deep = best
            size = top - bot
            cols[f"{p}_dist"][t] = d / a_t
            cols[f"{p}_size"][t] = size / a_t
            cols[f"{p}_age"][t] = t - i0
            fill = (top - deep) / size if p == "bull" else (deep - bot) / size
            cols[f"{p}_fill"][t] = float(np.clip(fill, 0, 1)) * 100
    out = pd.DataFrame(cols, index=bars.index)
    out["inside_bull"], out["inside_bear"], out["open_near"], out["new_gap"] = inside_bull, inside_bear, near, new
    return out


class FvgLayer(Strategy):
    name = "Fair value gaps (reading)"
    description = ("Shows every fair value gap from the moment it forms until price fills it (green = bullish, "
                   "red = bearish). Draws only, no trades.")
    params = {
        "read_from": Param("chart", choices=TIMEFRAMES, label="Read gaps from",
                           help="chart = this chart's candles. Or a higher timeframe, e.g. 1h gaps on a 5m chart."),
        "min_size": Param(0.25, 0.0, 3.0, "Ignore gaps smaller than (x ATR)", step=0.05,
                          help="Gaps smaller than this many average candle ranges are treated as noise."),
        "show_filled": Param(True, label="Keep filled gaps on the chart",
                             help="Yes: a filled gap stays drawn up to the candle that filled it. No: only open gaps."),
    }
    guide = """
## In short
A **fair value gap** (FVG) is a price range the market skipped in a hurry: in three candles, the
first candle's high is below the third candle's low (bullish), or its low is above the third's
high (bearish). Traders expect price to come back to fill such gaps, and to react there.
Green boxes = bullish gaps, red = bearish, from the moment the gap is known (the third candle's
close) until price trades all the way through it (filled).

## Settings
- *Read gaps from*: e.g. 1-hour gaps on a 5-minute chart (drawn at the exact time span).
- *Ignore gaps smaller than*: tiny gaps (a fraction of a normal candle) are noise.

## What it tells (inputs for the AI plan)
- The nearest open bullish gap below price and bearish gap above: how far, how big, how old, how much is already filled.
- Whether price is inside a gap now, how many open gaps are nearby, and whether a new gap just formed.
"""

    def compute(self, bars):
        idx = bars.index
        src, to_chart = bars, None
        if self.read_from != "chart" and isinstance(idx, pd.DatetimeIndex):
            from quantlab.mtf import frame
            htf, bin_of_bar, _ = frame(bars, self.read_from)
            if len(htf) < len(bars):
                src = htf
                firsts = np.searchsorted(bin_of_bar, np.arange(len(htf)), side="left")
                lasts = np.searchsorted(bin_of_bar, np.arange(len(htf)), side="right") - 1
                to_chart = (firsts, lasts)
        g = find_gaps(src, self.min_size)
        last = len(src) - 1
        for r in g.itertuples():
            filled = r.filled_i is not None and r.filled_i == r.filled_i
            if filled and not self.show_filled:
                continue
            a = r.i - 2                                    # draw from candle 1 of the pattern
            b = int(r.filled_i) if filled else last
            i0, i1 = (a, b) if to_chart is None else (to_chart[0][a], to_chart[1][b])
            self.box(idx[i0], idx[min(i1, len(idx) - 1)], r.top, r.bottom,
                     "--up" if r.side > 0 else "--down", alpha=0.18)
        return pd.Series(0.0, index=idx)
