"""AI dataset: every 15-minute moment, the chart's readings (layers 1-4) and what happened next.

    python -m quantlab.ai_dataset build              # 11 ETFs from Alpaca -> data/ai/<TICKER>.pkl.gz
    python -m quantlab.ai_dataset build SPY QQQ --rebuild
    python -m quantlab.ai_dataset scan               # which single readings carry information?

Decision moments: the close of the 5-minute candles at 9:45, 10:00, ... 15:30 New York (regular
hours). Target: from that close, does price move UP X or DOWN X first before 16:00?
X = a quarter of the average regular-hours daily range of the previous 14 days. Outcome "up" /
"down" (learned from), "unclear" (both in one 5m candle), "timeout" (neither by 16:00).

Readings (all known at the decision moment; see docs/AI_PLAN.md):
  * regime (layer 2) on 15m / 1h / 1d candles: state, efficiency, structure, compression, box position
  * legs (layer 1) on 15m / 1h: last confirmed leg's direction and size (ATR), pullback from its end
  * volume profile (layer 3): position vs yesterday's / composite value area, distance to POCs, density
  * fair value gaps (layer 4) on 5m / 1h: nearest open gap above/below, fill %, inside, nearby
  * context: time of day, weekday, overnight gap, move since the open, last hour, relative volume
The scan splits each reading into five groups (boundaries from 2017-24) and compares how often
"up" came first in each group, in A = 2017-2024 and B = 2025-today.
"""
import sys

import numpy as np
import pandas as pd

from . import download as dl

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "EWG", "EWJ", "GLD", "SLV", "USO", "FXE", "FXY"]
OPEN, CLOSE = 9 * 60 + 30, 16 * 60
FIRST_DECISION, LAST_DECISION = 9 * 60 + 45, 15 * 60 + 30
STEP_FRACTION = 0.25


def _wall(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    ny = idx.tz_convert("America/New_York") if idx.tz is not None else idx
    return ny.tz_localize(None)


def _closed_rows(bars: pd.DataFrame, tf: str):
    """(higher-timeframe candles, for every bar the index of the last CLOSED one by the bar's end, or -1)."""
    from .mtf import frame
    htf, _, ends = frame(bars, tf)
    step = pd.Series(bars.index[1:] - bars.index[:-1]).median() if len(bars) > 1 else pd.Timedelta("5min")
    bar_end = _wall(bars.index) + step
    k = np.searchsorted(np.asarray(ends), np.asarray(bar_end), side="right") - 1
    return htf, k


def _take(table: pd.DataFrame, k: np.ndarray, prefix: str) -> pd.DataFrame:
    vals = table.to_numpy()
    out = np.full((len(k), vals.shape[1]), np.nan, dtype=object if vals.dtype == object else float)
    ok = k >= 0
    out[ok] = vals[k[ok]]
    return pd.DataFrame(out, columns=[f"{prefix}{c}" for c in table.columns])


def leg_state(c: pd.DataFrame) -> pd.DataFrame:
    """Per candle: the last CONFIRMED candle leg (direction +1/-1, size in ATR) and how far price has
    pulled back from its end (0 = at the end, 1 = back at its start)."""
    from strategies.candle_legs import candle_legs
    from strategies.market_regime import _atr
    n = len(c)
    t = candle_legs(c)
    out = pd.DataFrame({"leg_dir": np.nan, "leg_size": np.nan, "leg_pullback": np.nan}, index=c.index)
    if len(t) < 2:
        return out
    known = np.where(t["run_end"].to_numpy() + 1 < n, t["known_i"].to_numpy(), n + 10)
    known = np.maximum.accumulate(known)
    nk = np.searchsorted(known, np.arange(n), side="right")
    price, high = t["price"].to_numpy(float), (t["kind"] == "high").to_numpy()
    close, atr = c["close"].to_numpy(float), _atr(c, 14)
    ok = nk >= 2
    e, s = np.where(ok, nk - 1, 0), np.where(ok, nk - 2, 0)
    size = price[e] - price[s]
    out["leg_dir"] = np.where(ok, np.where(high[e], 1.0, -1.0), np.nan)
    out["leg_size"] = np.where(ok, np.abs(size) / atr, np.nan)
    out["leg_pullback"] = np.where(ok & (size != 0), (price[e] - close) / np.where(size != 0, size, 1), np.nan)
    return out


def regime_state(c: pd.DataFrame) -> pd.DataFrame:
    from strategies.market_regime import regime_table
    r = regime_table(c)
    st = r["state"].astype(str)
    return pd.DataFrame({"up": (st == "up").astype(float), "down": (st == "down").astype(float),
                         "range": (st == "range").astype(float), "efficiency": r["efficiency"],
                         "structure": r["structure"], "compression": r["compression"],
                         "box_pos": r["box_position"]}, index=c.index)


def build(bars: pd.DataFrame, step_fraction: float = STEP_FRACTION) -> pd.DataFrame:
    """The dataset for one market: one row per decision moment."""
    from strategies.fvg_layer import fvg_table
    from strategies.volume_profile import profile_table
    wall = _wall(bars.index)
    minute = (wall.hour * 60 + wall.minute).to_numpy() + 5          # the 5m candle's CLOSE
    day = pd.Index(wall.date)
    o, h, l, c, v = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    rth = (minute - 5 >= OPEN) & (minute <= CLOSE)
    # daily facts (regular hours) and the step X
    df = pd.DataFrame({"day": day, "h": h, "l": l, "o": o, "c": c, "v": v, "m": minute})
    r = df[rth]
    daily = r.groupby("day").agg(hi=("h", "max"), lo=("l", "min"), op=("o", "first"), cl=("c", "last"))
    daily["range"] = (daily.hi - daily.lo) / daily.cl
    daily["avg_range"] = daily["range"].shift(1).rolling(14, min_periods=5).mean()     # previous days only
    daily["prev_close"] = daily["cl"].shift(1)
    first_hour_vol = r.groupby(["day", "m"]).v.sum().groupby(level=0).cumsum()
    # readings
    feats = []
    for tf in ("15m", "1h", "1d"):
        htf, k = _closed_rows(bars, tf)
        feats.append(_take(regime_state(htf), k, f"reg{tf}_"))
        if tf != "1d":
            feats.append(_take(leg_state(htf), k, f"leg{tf}_"))
    atr5 = pd.Series(np.maximum(h - l, 1e-12)).rolling(14, min_periods=3).mean().to_numpy()
    vp = profile_table(bars)
    vp_f = pd.DataFrame({"vp_prev_pos": vp["prev_position"].to_numpy(), "vp_comp_pos": vp["comp_position"].to_numpy(),
                         "vp_density": vp["density"].to_numpy(),
                         "vp_prev_poc_dist": (c - vp["prev_poc"].to_numpy()) / atr5,
                         "vp_dev_poc_dist": (c - vp["dev_poc"].to_numpy()) / atr5})
    feats.append(vp_f)
    fv = fvg_table(bars)
    fv5 = pd.DataFrame({f"fvg5m_{k}": fv[k].astype(float).to_numpy() for k in
                        ("bull_dist", "bull_size", "bull_fill", "bear_dist", "bear_size", "bear_fill",
                         "inside_bull", "inside_bear", "open_near")})
    feats.append(fv5)
    htf1, k1 = _closed_rows(bars, "1h")
    fv1 = fvg_table(htf1)[["bull_dist", "bull_fill", "bear_dist", "bear_fill", "inside_bull", "inside_bear"]]
    feats.append(_take(fv1.astype(float), k1, "fvg1h_"))
    F = pd.concat(feats, axis=1)
    F.index = bars.index
    # decision moments and context
    dec = np.flatnonzero(rth & (minute >= FIRST_DECISION) & (minute <= LAST_DECISION) & (minute % 15 == 0))
    rows = []
    day_codes = pd.factorize(day)[0]
    for e in dec:
        d = day[e]
        if d not in daily.index:
            continue
        info = daily.loc[d]
        X = step_fraction * info["avg_range"] * c[e] if info["avg_range"] == info["avg_range"] else np.nan
        if not X > 0:
            continue
        # outcome: the rest of today's regular hours
        j = e + 1
        up = down = None
        while j < len(bars) and day_codes[j] == day_codes[e] and minute[j] <= CLOSE:
            hit_up, hit_dn = h[j] >= c[e] + X, l[j] <= c[e] - X
            if hit_up or hit_dn:
                up, down = hit_up, hit_dn
                break
            j += 1
        if up is None:
            last = j - 1
            outcome, ret = "timeout", (c[last] - c[e]) / X
        elif up and down:
            outcome, ret = "unclear", 0.0
        else:
            outcome, ret = ("up", 1.0) if up else ("down", -1.0)
        open_ = info["op"]
        prev_c = info["prev_close"]
        hour_ago = e - 12 if e >= 12 and day_codes[e - 12] == day_codes[e] else None
        dk = pd.Timestamp(d)
        vol_now = first_hour_vol.get((d, minute[e]), np.nan)
        hist = first_hour_vol.xs(minute[e], level=1) if minute[e] in first_hour_vol.index.get_level_values(1) else None
        rel_vol = np.nan
        if hist is not None:
            past = hist[hist.index < d].tail(14)
            if len(past) >= 5 and past.mean() > 0:
                rel_vol = vol_now / past.mean()
        rows.append({"time": bars.index[e], "minute": minute[e] - OPEN, "weekday": dk.weekday(),
                     "gap": (open_ / prev_c - 1) / info["avg_range"] if prev_c == prev_c else np.nan,
                     "since_open": (c[e] / open_ - 1) / info["avg_range"],
                     "last_hour": (c[e] / c[hour_ago] - 1) / info["avg_range"] if hour_ago is not None else np.nan,
                     "rel_volume": rel_vol, "vol_level": info["avg_range"],
                     "step_bp": X / c[e] * 1e4, "outcome": outcome, "result": ret, "_i": e})
    D = pd.DataFrame(rows)
    if D.empty:
        return D
    D = pd.concat([D.reset_index(drop=True), F.iloc[D["_i"].to_numpy()].reset_index(drop=True)], axis=1)
    return D.drop(columns="_i")


TARGET_COLS = {"time", "outcome", "result", "ticker", "step_bp"}


def scan(D: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    """Each reading split into five groups (boundaries from A): up-first % in the lowest and highest
    group, A vs B. 'agree' = both periods lean the same way. Sorted by the weaker period's spread."""
    D = D[D.outcome.isin(["up", "down"])].copy()
    t = pd.DatetimeIndex(D["time"])
    t = t.tz_convert("America/New_York").tz_localize(None) if t.tz is not None else t
    D["period"] = np.where(t >= B_START, "B", np.where(t >= A_START, "A", "-"))
    D = D[D.period != "-"]
    D["y"] = (D.outcome == "up").astype(float)
    base = {p: D.loc[D.period == p, "y"].mean() * 100 for p in ("A", "B")}
    rows = []
    for col in [c for c in D.columns if c not in TARGET_COLS | {"period", "y"}]:
        x = pd.to_numeric(D[col], errors="coerce")
        a = x[D.period == "A"].dropna()
        if a.nunique() < 2:
            continue
        if a.nunique() <= 5:
            lo_mask, hi_mask = x == a.min(), x == a.max()
        else:
            q1, q4 = a.quantile([0.2, 0.8]).to_numpy()
            if q1 == q4:
                continue
            lo_mask, hi_mask = x <= q1, x >= q4
        row = {"reading": col}
        for p in ("A", "B"):
            m = D.period == p
            lo, hi = D.loc[m & lo_mask, "y"], D.loc[m & hi_mask, "y"]
            row[f"{p} low %"] = lo.mean() * 100 if len(lo) else np.nan
            row[f"{p} high %"] = hi.mean() * 100 if len(hi) else np.nan
            row[f"{p} spread"] = row[f"{p} high %"] - row[f"{p} low %"]
            n = min(len(lo), len(hi))
            row[f"{p} +/-"] = 196 * np.sqrt(0.25 * 2 / n) if n else np.nan
        row["agree"] = np.sign(row["A spread"]) == np.sign(row["B spread"])
        row["score"] = min(abs(row["A spread"]), abs(row["B spread"])) if row["agree"] else 0.0
        rows.append(row)
    out = pd.DataFrame(rows).set_index("reading").sort_values("score", ascending=False)
    out.attrs["base"] = base
    out.attrs["n"] = {p: int((D.period == p).sum()) for p in ("A", "B")}
    return out.head(top)


def show_scan(s: pd.DataFrame) -> str:
    t = s.copy().astype(object)
    for c in s.columns:
        if c == "agree":
            t[c] = ["yes" if v else "no" for v in s[c]]
        else:
            t[c] = [("" if v != v else (f"{v:+.1f}" if "spread" in c else f"{v:.1f}")) for v in s[c]]
    b, n = s.attrs.get("base", {}), s.attrs.get("n", {})
    head = (f"Up-first baseline: A {b.get('A', np.nan):.1f}% ({n.get('A', 0):,} moments), "
            f"B {b.get('B', np.nan):.1f}% ({n.get('B', 0):,}). 'low'/'high' = the lowest / highest fifth of the "
            f"reading; spread = high - low; +/- = rough 95% range of a spread.")
    return head + "\n" + t.to_string()


def path(ticker: str):
    return dl.DATA_DIR / "ai" / f"{ticker.replace(':', '_')}.pkl.gz"


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = args[0], args[1:]
    rebuild = "--rebuild" in rest
    tickers = [a for a in rest if not a.startswith("--")] or ETFS
    if cmd == "build":
        from .intraday_edges import load_alpaca
        for t in tickers:
            p = path(t)
            if p.exists() and not rebuild:
                print(f"  {t:6s} already built ({p.name}); --rebuild to redo")
                continue
            try:
                bars = dl.load_bars(t, "5m") if t.upper().startswith(("MT5:", "CSV:")) else load_alpaca(t)
                print(f"  {t:6s} {len(bars):,} candles: building (a minute or two)...", flush=True)
                D = build(bars)
            except Exception as e:
                print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
                continue
            D.insert(0, "ticker", t)
            p.parent.mkdir(parents=True, exist_ok=True)
            D.to_pickle(p)
            print(f"  {t:6s} {len(D):,} moments -> {p}")
    elif cmd == "scan":
        parts = [pd.read_pickle(path(t)) for t in tickers if path(t).exists()]
        if not parts:
            print("  No datasets yet: run  python -m quantlab.ai_dataset build  first.")
            return
        D = pd.concat(parts, ignore_index=True)
        print(f"  {len(D):,} moments from {len(parts)} markets; outcomes: "
              + ", ".join(f"{k} {v:.0%}" for k, v in D.outcome.value_counts(normalize=True).items()))
        print()
        print(show_scan(scan(D)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
