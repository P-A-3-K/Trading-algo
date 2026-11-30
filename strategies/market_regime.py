"""Market regime: trending up, trending down, or in a range, read from the candle legs.

Built on the "Candle legs" rules (strategies/candle_legs.py), with no look-ahead:
  * Major swings: the legs' turning points, ignoring pullbacks smaller than `size_atr` x ATR(14)
    (they're merged into the bigger leg). A major swing is CONFIRMED once price has moved that
    far away from it.
  * State (Dow theory on the confirmed major swings, as a trader reads structure):
    uptrend = higher high AND higher low; downtrend = lower high AND lower low; otherwise a range,
    its box = the last two major highs and lows. A trend ends as soon as a candle CLOSES beyond
    its last major low (uptrend) / high (downtrend); a range ends when price closes outside the box.
  * Scores (lower panel, inputs for the AI plan, docs/AI_PLAN.md), over the last `legs` legs:
    efficiency = net move / distance travelled by the legs (1 = straight, 0 = back and forth);
    structure = share of recent highs and lows that were higher than the one before;
    compression = ATR(14) / ATR(100) (below 1 = quieter than normal).
regime_table() gives all of it per candle. This draws only: it never trades.
"""
import numpy as np
import pandas as pd

from quantlab.strategy import Param, Strategy

STATES = ("up", "down", "range", "unclear")
COLORS = {"up": "--up", "down": "--down", "range": "--l1"}
LABELS = {"up": "uptrend", "down": "downtrend", "range": "range"}
TIMEFRAMES = ("chart", "15m", "30m", "1h", "4h", "1d")


def _atr(bars: pd.DataFrame, n: int) -> np.ndarray:
    h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - prev), abs(l - prev)))
    return pd.Series(tr).rolling(n, min_periods=max(2, n // 3)).mean().to_numpy()


def major_swings(bars: pd.DataFrame, size_atr: float = 1.5) -> pd.DataFrame:
    """The candle legs' turning points, keeping only swings of at least `size_atr` x ATR(14): smaller
    pullbacks are merged into the bigger leg (a zigzag over the leg points). Each major point is
    CONFIRMED when price has moved `size_atr` x ATR away from it (the candle where that is known)."""
    from strategies.candle_legs import candle_legs
    n = len(bars)
    t = candle_legs(bars)
    if not len(t):
        return pd.DataFrame(columns=["i", "price", "kind", "confirmed_i"])
    atr = _atr(bars, 14)
    known = np.where(t["run_end"].to_numpy() + 1 < n, t["known_i"].to_numpy(), n + 10)
    pts = list(zip(t["i"].to_numpy(), t["price"].to_numpy(float), (t["kind"] == "high").to_numpy(), known))
    out = []                                     # [i, price, is_high, confirmed_i]
    cand = None                                  # the current extreme, not yet confirmed
    for i, p, hi, k in pts:
        a = atr[min(i, n - 1)]
        if a != a:
            continue
        if cand is None:
            cand = [i, p, hi, None]
            continue
        if hi == cand[2]:                        # same kind: a more extreme one replaces it
            if (hi and p > cand[1]) or (not hi and p < cand[1]):
                cand = [i, p, hi, None]
        elif abs(p - cand[1]) >= size_atr * a:   # opposite kind, far enough: the candidate is a real swing
            cand[3] = k                          # known once this opposite point is confirmed
            out.append(cand)
            cand = [i, p, hi, None]
    m = pd.DataFrame(out, columns=["i", "price", "is_high", "confirmed_i"])
    m["kind"] = np.where(m["is_high"], "high", "low")
    m["confirmed_i"] = np.maximum.accumulate(m["confirmed_i"].to_numpy()) if len(m) else m["confirmed_i"]
    return m[["i", "price", "kind", "confirmed_i"]]


def regime_table(bars: pd.DataFrame, legs: int = 8, trend_efficiency: float = 0.20,
                 range_efficiency: float = 0.20, size_atr: float = 1.5) -> pd.DataFrame:
    """Per candle: state, efficiency, structure, compression, the box and where price sits in it."""
    from strategies.candle_legs import candle_legs
    n = len(bars)
    t = candle_legs(bars)
    known = t["known_i"].to_numpy() if len(t) else np.array([], int)
    if len(t):                                             # the last run hasn't ended: not confirmed
        known = np.where(t["run_end"].to_numpy() + 1 < n, known, n + 10)
        known = np.maximum.accumulate(known)
    price, high = t["price"].to_numpy(float), (t["kind"] == "high").to_numpy()
    # stats per number of confirmed points k (window = the last legs+1 points)
    m = len(t)
    eff, struct, net, top, bot = (np.full(m + 1, np.nan) for _ in range(5))
    for k in range(legs + 1, m + 1):
        p, hk = price[k - legs - 1:k], high[k - legs - 1:k]
        travelled = np.abs(np.diff(p)).sum()
        eff[k] = abs(p[-1] - p[0]) / travelled if travelled > 0 else np.nan
        hs, ls = p[hk], p[~hk]
        comps = (len(hs) - 1) + (len(ls) - 1)
        ups = int((np.diff(hs) > 0).sum() + (np.diff(ls) > 0).sum())
        struct[k] = ups / comps if comps > 0 else np.nan
        net[k] = p[-1] - p[0]
        top[k], bot[k] = p.max(), p.min()
    nk = np.searchsorted(known, np.arange(n), side="right") if m else np.zeros(n, int)   # confirmed by candle i
    e, s, d, tp, bt = eff[nk], struct[nk], net[nk], top[nk], bot[nk]
    # The STATE, as a trader reads it (Dow theory on the major swings, confirmed ones only):
    # up = higher high AND higher low; down = lower high AND lower low; otherwise a range (box =
    # the last two major highs/lows). A trend ends at once when a candle CLOSES beyond its last
    # major low (uptrend) / high (downtrend).
    close = bars["close"].to_numpy(float)
    mj = major_swings(bars, size_atr)
    state = np.full(n, "unclear", dtype=object)
    tp, bt = np.full(n, np.nan), np.full(n, np.nan)
    if len(mj) >= 4:
        conf = mj["confirmed_i"].to_numpy()
        mh = (mj["kind"] == "high").to_numpy()
        mp = mj["price"].to_numpy(float)
        ncf = np.searchsorted(conf, np.arange(n), side="right")
        last_k, cur, guard = -1, "unclear", np.nan
        box = (np.nan, np.nan)
        for i in range(n):
            k = ncf[i]
            if k != last_k:                       # a new major swing was confirmed: re-read
                last_k = k
                hs, ls = mp[:k][mh[:k]], mp[:k][~mh[:k]]
                if len(hs) >= 2 and len(ls) >= 2:
                    hh, hl = hs[-1] > hs[-2], ls[-1] > ls[-2]
                    if hh and hl:
                        cur, guard = "up", ls[-1]
                    elif not hh and not hl:
                        cur, guard = "down", hs[-1]
                    else:
                        cur, guard = "range", np.nan
                    box = (max(hs[-1], hs[-2]), min(ls[-1], ls[-2]))
            if cur == "up" and close[i] < guard:          # break of structure ends the trend
                cur = "unclear"
            elif cur == "down" and close[i] > guard:
                cur = "unclear"
            elif cur == "range" and (close[i] > box[0] or close[i] < box[1]):
                cur = "unclear"                            # left the box
            state[i] = cur
            if cur == "range":
                tp[i], bt[i] = box
    pos = np.where((state == "range") & (tp > bt), (close - bt) / np.where(tp > bt, tp - bt, 1), np.nan)
    a14, a100 = _atr(bars, 14), _atr(bars, 100)
    return pd.DataFrame({"state": state, "efficiency": e, "structure": s, "compression": a14 / a100,
                         "box_top": np.where(state == "range", tp, np.nan),
                         "box_bottom": np.where(state == "range", bt, np.nan), "box_position": pos},
                        index=bars.index)


def segments(states: np.ndarray, min_len: int):
    """[(first, last, state)] for runs of the same state at least min_len candles long (not 'unclear')."""
    out, i, n = [], 0, len(states)
    while i < n:
        j = i
        while j + 1 < n and states[j + 1] == states[i]:
            j += 1
        if states[i] != "unclear" and j - i + 1 >= min_len:
            out.append((i, j, states[i]))
        i = j + 1
    return out


class MarketRegime(Strategy):
    name = "Market regime (trend / range)"
    description = ("Reads whether the market is trending up, trending down or consolidating, from the candle "
                   "legs: green/red boxes for trends, blue boxes for ranges. Draws only, no trades.")
    params = {
        "read_from": Param("chart", choices=TIMEFRAMES, label="Read the regime from",
                           help="chart = this chart's own candles. Or a higher timeframe, e.g. 4h regimes on a 15m chart."),
        "legs": Param(8, 3, 20, "Legs for the scores",
                      help="How many recent confirmed legs the efficiency and structure scores (lower panel) use."),
        "size_atr": Param(1.5, 0.5, 6.0, "Ignore swings smaller than (x ATR)", step=0.25,
                          help="Pullbacks smaller than this many average candle ranges are merged into the bigger "
                               "leg. Higher = only the big structure counts (slower, steadier states)."),
        "min_candles": Param(6, 1, 100, "Draw states lasting at least (candles)",
                             help="Hide very short flickers between states."),
    }
    guide = """
## In short
Tells, at every candle, whether the market is **trending up**, **trending down** or in a **range**,
the way a trader reads structure, using only swings that were already confirmed (no hindsight).
Trends get green/red boxes, ranges blue boxes; the scores are in the lower panel.

## How it reads structure
- **Major swings**: the candle legs' turning points, but pullbacks smaller than *Ignore swings smaller than* x the average candle range (ATR) are merged into the bigger leg, as the eye ignores tiny wiggles.
- **Uptrend**: the last major high is higher than the one before AND the last major low is higher too. **Downtrend**: both lower.
- **Range**: mixed (e.g. higher high but lower low): the box spans the last two major highs and lows.
- A trend ends as soon as a candle **closes** beyond its last major low (or high): the break of structure. A range ends when price closes outside the box. Until the next swing is confirmed the state is "unclear".

## The scores (lower panel)
- **Efficiency**: net move / total distance the recent legs travelled (1 = straight, 0 = back and forth).
- **Structure**: share of recent highs and lows that were higher than the one before.
- **Compression**: volatility now / normal (ATR 14 / ATR 100). Below 1 = quieting down, often before a breakout.

## Watch out
- A swing is only confirmed once price has moved away from it, so states change a little after the turn you see.
- Adjust *Ignore swings smaller than* until the trends and ranges match how you read the chart.
"""

    def compute(self, bars):
        idx = bars.index
        if self.read_from == "chart" or not isinstance(idx, pd.DatetimeIndex):
            src, to_chart = bars, None
        else:
            from quantlab.mtf import frame
            htf, bin_of_bar, _ = frame(bars, self.read_from)
            if len(htf) >= len(bars):
                src, to_chart = bars, None
            else:
                src = htf
                firsts = np.searchsorted(bin_of_bar, np.arange(len(htf)), side="left")
                lasts = np.searchsorted(bin_of_bar, np.arange(len(htf)), side="right") - 1
                to_chart = (firsts, lasts)
        rt = regime_table(src, self.legs, size_atr=self.size_atr)
        st = rt["state"].to_numpy()
        hi, lo = src["high"].to_numpy(float), src["low"].to_numpy(float)
        for a, b, state in segments(st, self.min_candles):
            if state == "range":
                top, bottom = np.nanmax(rt["box_top"].to_numpy()[a:b + 1]), np.nanmin(rt["box_bottom"].to_numpy()[a:b + 1])
            else:
                top, bottom = hi[a:b + 1].max(), lo[a:b + 1].min()
            i0, i1 = (a, b) if to_chart is None else (to_chart[0][a], to_chart[1][b])
            if i1 >= i0:
                self.box(idx[i0], idx[min(i1, len(idx) - 1)], top, bottom, COLORS[state], LABELS[state])
        if to_chart is None:
            self.plot("Efficiency", rt["efficiency"], pane="lower")
            self.plot("Structure (share rising)", rt["structure"], pane="lower", style="step")
            self.plot("Compression (ATR 14/100)", rt["compression"], pane="lower")
        return pd.Series(0.0, index=idx)
