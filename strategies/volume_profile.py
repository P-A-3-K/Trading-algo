"""Volume profile: where volume actually traded, per session, from 5-minute candles.

Approximation (as most charting platforms do without tick data): each candle's volume is spread
evenly over the price bins between its low and its high. Bins are about half a typical
regular-hours 5-minute range. Only regular hours (9:30-16:00 New York) count.

Per session: POC (point of control, the most-traded price) and the value area (the band around the
POC holding `value_area` % of the volume: VAL at its bottom, VAH at its top).
profile_table() gives, for every candle and using only what was known then (no look-ahead):
  * yesterday's POC / VAH / VAL and where price is against them (0 = at VAL, 1 = at VAH),
  * the same for a composite of the last `composite_days` sessions,
  * density: volume at the current price in the composite vs a typical bin (below 0.5 = thin area),
  * today's developing POC (from today's candles so far).
Needs intraday candles (5m-1h). This draws only: it never trades.
"""
import math

import numpy as np
import pandas as pd

from quantlab.strategy import Param, Strategy

OPEN, CLOSE = 9 * 60 + 30, 16 * 60
MAX_BINS = 20_000


def nice_bin(x: float) -> float:
    """Round a bin size to 1, 2, 2.5 or 5 x a power of ten."""
    if not x > 0:
        return 0.01
    p = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * p >= x:
            return m * p
    return 10 * p


def sessions(bars: pd.DataFrame):
    """(regular-hours mask, New York trading date per bar)."""
    ny = bars.index.tz_convert("America/New_York")
    m = (ny.hour * 60 + ny.minute).to_numpy()
    return (m >= OPEN) & (m < CLOSE), pd.Index(ny.date)


def value_area(vol: np.ndarray, pct: float = 0.70):
    """(poc, lo, hi) bin positions in a dense profile: expand from the POC towards the heavier side
    until `pct` of the volume is inside."""
    if not len(vol) or vol.sum() <= 0:
        return None
    poc = int(np.argmax(vol))
    lo = hi = poc
    acc, total = vol[poc], vol.sum()
    while acc < pct * total and (lo > 0 or hi < len(vol) - 1):
        up = vol[hi + 1] if hi + 1 < len(vol) else -1.0
        down = vol[lo - 1] if lo > 0 else -1.0
        if up >= down:
            hi += 1
            acc += up
        else:
            lo -= 1
            acc += down
    return poc, lo, hi


def _spread(lo_k: np.ndarray, hi_k: np.ndarray, vol: np.ndarray, rows: np.ndarray, kmin: int, n_rows: int, width: int):
    """Add each candle's volume evenly over its bins into a (n_rows x width) matrix."""
    out = np.zeros((n_rows, width), dtype=np.float64)
    count = hi_k - lo_k + 1
    rep = np.repeat(np.arange(len(lo_k)), count)
    offs = np.arange(rep.size) - np.repeat(np.cumsum(count) - count, count)
    cols = (lo_k[rep] + offs) - kmin
    np.add.at(out, (rows[rep], cols), (vol / count)[rep])
    return out


class Profiles:
    """All session profiles of a bar series (regular hours), on one common bin grid."""

    def __init__(self, bars: pd.DataFrame, value_pct: float = 0.70):
        self.rth, self.date = sessions(bars)
        r = bars[self.rth]
        rng = (r["high"] - r["low"]).to_numpy(float)
        self.bin = nice_bin(float(np.median(rng[rng > 0])) / 2 if (rng > 0).any() else 0.01)
        lo_all, hi_all = float(r["low"].min()), float(r["high"].max())
        while (hi_all - lo_all) / self.bin > MAX_BINS:
            self.bin = nice_bin(self.bin * 2.01)
        self.kmin = int(math.floor(lo_all / self.bin)) if len(r) else 0
        width = (int(math.floor(hi_all / self.bin)) - self.kmin + 1) if len(r) else 1
        self.days = pd.Index(sorted(set(self.date[self.rth])))
        day_of = self.days.get_indexer(self.date[self.rth])
        lo_k = np.floor(r["low"].to_numpy(float) / self.bin).astype(int)
        hi_k = np.maximum(np.floor(r["high"].to_numpy(float) / self.bin).astype(int), lo_k)
        v = np.nan_to_num(r["volume"].to_numpy(float))
        self.matrix = _spread(lo_k, hi_k, v, day_of, self.kmin, len(self.days), width) if len(r) else \
            np.zeros((0, width))
        self.value_pct = value_pct

    def price(self, col: float) -> float:
        return (self.kmin + col) * self.bin

    def levels(self, vol: np.ndarray):
        """(poc, vah, val) prices of a dense profile row, or NaNs."""
        va = value_area(vol, self.value_pct)
        if va is None:
            return np.nan, np.nan, np.nan
        poc, lo, hi = va
        return self.price(poc + 0.5), self.price(hi + 1), self.price(lo)


def profile_table(bars: pd.DataFrame, composite_days: int = 5, value_pct: float = 0.70) -> pd.DataFrame:
    """Per candle: yesterday's and the composite's POC/VAH/VAL, position, density, developing POC."""
    P = Profiles(bars, value_pct)
    n, D = len(bars), len(P.days)
    prev = np.array([P.levels(P.matrix[d]) for d in range(D)]).reshape(D, 3) if D else np.zeros((0, 3))
    cum = np.vstack([np.zeros((1, P.matrix.shape[1])), np.cumsum(P.matrix, axis=0)]) if D else None
    comp = np.full((D, 3), np.nan)
    comp_rows = []
    for d in range(D):
        a = max(0, d - composite_days + 1)
        row = cum[d + 1] - cum[a]
        comp_rows.append(row)
        comp[d] = P.levels(row)
    # for each bar: the last session strictly BEFORE its date
    j = P.days.searchsorted(P.date, side="left") - 1 if D else np.full(n, -1)
    ok = j >= 0
    jj = np.where(ok, j, 0)
    close = bars["close"].to_numpy(float)
    pick = lambda arr, c: np.where(ok, arr[jj, c], np.nan) if D else np.full(n, np.nan)
    p_poc, p_vah, p_val = pick(prev, 0), pick(prev, 1), pick(prev, 2)
    c_poc, c_vah, c_val = pick(comp, 0), pick(comp, 1), pick(comp, 2)
    pos = lambda val, vah: np.where(vah > val, (close - val) / np.where(vah > val, vah - val, 1), np.nan)
    # density at the current price in the composite known before today
    dens = np.full(n, np.nan)
    if D:
        meds = np.array([np.median(r[r > 0]) if (r > 0).any() else np.nan for r in comp_rows])
        col = np.floor(close / P.bin).astype(int) - P.kmin
        inside = ok & (col >= 0) & (col < P.matrix.shape[1])
        for i in np.flatnonzero(inside):
            m = meds[jj[i]]
            dens[i] = comp_rows[jj[i]][col[i]] / m if m and m == m else np.nan
    # today's developing POC from today's regular-hours candles so far
    dev = np.full(n, np.nan)
    rth_idx = np.flatnonzero(P.rth)
    if len(rth_idx):
        day_of = P.days.get_indexer(P.date[rth_idx])
        lo_k = np.floor(bars["low"].to_numpy(float)[rth_idx] / P.bin).astype(int)
        hi_k = np.maximum(np.floor(bars["high"].to_numpy(float)[rth_idx] / P.bin).astype(int), lo_k)
        v = np.nan_to_num(bars["volume"].to_numpy(float)[rth_idx])
        for d in np.unique(day_of):
            sel = np.flatnonzero(day_of == d)
            k0 = lo_k[sel].min()
            mat = _spread(lo_k[sel], hi_k[sel], v[sel], np.arange(len(sel)), k0, len(sel),
                          hi_k[sel].max() - k0 + 1)
            run = np.cumsum(mat, axis=0)
            dev[rth_idx[sel]] = (k0 + np.argmax(run, axis=1) + 0.5) * P.bin
        # after the close, today's finished POC holds until the next session
        s = pd.Series(dev, index=bars.index)
        same_day = pd.Series(P.date, index=bars.index)
        dev = s.groupby(same_day.values).ffill().to_numpy()
    return pd.DataFrame({"prev_poc": p_poc, "prev_vah": p_vah, "prev_val": p_val,
                         "prev_position": pos(p_val, p_vah), "comp_poc": c_poc, "comp_vah": c_vah,
                         "comp_val": c_val, "comp_position": pos(c_val, c_vah), "density": dens,
                         "dev_poc": dev}, index=bars.index)


class VolumeProfile(Strategy):
    name = "Volume profile (sessions)"
    description = ("Where volume actually traded each session: POC (most-traded price) and value area (70% of "
                   "the volume), drawn as a profile per day, plus yesterday's levels as lines. Draws only.")
    params = {
        "profile_days": Param(15, 1, 120, "Draw the profile of the last (sessions)",
                              help="Each session's profile is drawn at the start of that day. More = slower page."),
        "value_area": Param(70, 50, 95, "Value area (% of volume)",
                            help="The band around the POC holding this share of the session's volume. 70 is standard."),
        "composite_days": Param(5, 2, 60, "Composite: last (sessions)",
                                help="For the bigger-picture readings (composite POC / value area, thin areas)."),
        "show_lines": Param(True, label="Yesterday's POC / VAH / VAL as lines",
                            help="Step lines through each day at the previous session's levels."),
    }
    guide = """
## In short
Shows **where volume actually traded**, session by session (regular hours 9:30-16:00 New York):
- **POC** (point of control): the most-traded price of the session (orange bar).
- **Value area**: the band around the POC holding 70% of the volume (blue bars); its top is **VAH**, its bottom **VAL**. Grey bars are outside value.
- Lines: **yesterday's** POC, VAH and VAL carried through today, the levels traders watch.

## How it's built
Each 5-minute candle's volume is spread evenly over the prices between its low and high (the usual approximation without tick data). The bins are about half a typical 5-minute range.

## What it tells (inputs for the AI plan)
- Is price inside yesterday's value, above it (accepted higher) or below it?
- Is price in a **thick** area (lots of volume traded there: price tends to stall) or a **thin** one (price moved through fast: it tends to move through again)?

## Watch out
- Needs intraday candles with real volume (stocks/ETFs). CFDs (MT5) only have tick volume, a rough stand-in.
"""

    def compute(self, bars):
        idx = bars.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or len(bars) < 10:
            return pd.Series(0.0, index=idx)
        P = Profiles(bars, self.value_area / 100)
        if self.show_lines:
            t = profile_table(bars, self.composite_days, self.value_area / 100)
            self.plot("Yesterday POC", t["prev_poc"], style="step", color="--l2")
            self.plot("Yesterday VAH", t["prev_vah"], style="step", color="--l1")
            self.plot("Yesterday VAL", t["prev_val"], style="step", color="--l1")
        rth_idx = np.flatnonzero(P.rth)
        day_of = P.days.get_indexer(P.date[rth_idx])
        for d in range(max(0, len(P.days) - self.profile_days), len(P.days)):
            sel = rth_idx[day_of == d]
            vol = P.matrix[d]
            va = value_area(vol, self.value_area / 100)
            if va is None or not len(sel):
                continue
            poc, lo, hi = va
            top, width = vol.max(), len(sel) - 1
            for col in np.flatnonzero(vol > 0):
                span = int(round(vol[col] / top * width * 0.6))
                color = "--l2" if col == poc else ("--l1" if lo <= col <= hi else "--muted")
                self.box(idx[sel[0]], idx[sel[0] + span], P.price(col + 1), P.price(col), color, alpha=0.35)
        return pd.Series(0.0, index=idx)
