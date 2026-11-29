"""Leg events: when price comes back to 50% of a leg, does it reach the leg's END or its START first?

    python -m quantlab.leg_events                         # 11 ETFs, 1h legs, daily context
    python -m quantlab.leg_events SPY QQQ --leg 4h --context 1d --days 5
    python -m quantlab.leg_events MT5:US100.cash --leg 1h

The rules (no look-ahead):
  * Legs come from the "Candle legs" rules (strategies/candle_legs.py) on `--leg` candles,
    built from 5-minute data.
  * A leg is KNOWN when the first candle of the other colour closes. From then on (5m candles):
    if price returns to 50% of the leg before going beyond the leg's end, that's an EVENT.
    (Already past 50%, or past the start, when the leg became known: skipped.)
  * Outcome from the event candle: "end" (the leg's end is reached first: a with-the-leg trade
    from 50% wins 1:1), "start" (the start is reached first: it loses), "unclear" (both in one
    5m candle), "timeout" (neither within --days calendar days).
  * Context: the colour of the current --context run (from the last CLOSED context candle):
    "with" = the leg went the same way, "against" = the other way.
Judged on A = 2017-2024 and B = 2025-today. Baseline = 50%. Results in data/edges/leg_events.csv.
"""
import sys

import numpy as np
import pandas as pd

from . import download as dl

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "EWG", "EWJ", "GLD", "SLV", "USO", "FXE", "FXY"]


def _colour_dir(htf: pd.DataFrame) -> np.ndarray:
    """+1/-1 per higher-timeframe candle: its colour, dojis taking the colour before them."""
    sign = np.sign(htf["close"].to_numpy(float) - htf["open"].to_numpy(float))
    for i in range(1, len(sign)):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    return sign


def events(bars: pd.DataFrame, leg_tf: str = "1h", context_tf: str = "1d", days: float = 5.0) -> pd.DataFrame:
    """Every 50%-retracement event of `leg_tf` legs in 5m (or any finer) bars, with outcome and context."""
    from strategies.candle_legs import candle_legs
    from .mtf import frame
    htf, bin_of_bar, _ = frame(bars, leg_tf)
    if len(htf) >= len(bars):
        raise ValueError(f"--leg {leg_tf} must be a higher timeframe than the data")
    legs = candle_legs(htf)
    ctx, ctx_bin, _ = frame(bars, context_tf)
    ctx_dir = _colour_dir(ctx)
    # the context timeframe's own candle legs; a point is usable once it's KNOWN (its known_i closed)
    cl = candle_legs(ctx)
    cl_known = cl["known_i"].to_numpy() if len(cl) else np.array([], int)
    cl_known = np.where(cl["run_end"].to_numpy() + 1 < len(ctx), cl_known, len(ctx) + 1) if len(cl) else cl_known
    cl_price, cl_high = cl["price"].to_numpy(float), (cl["kind"] == "high").to_numpy()
    atr = (htf["high"] - htf["low"]).rolling(14, min_periods=5).mean().to_numpy()
    htf_h, htf_l = htf["high"].to_numpy(float), htf["low"].to_numpy(float)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    idx = bars.index
    wall = idx.tz_convert("America/New_York") if idx.tz is not None else idx
    minute = (wall.hour * 60 + wall.minute).to_numpy()
    horizon = pd.Timedelta(days=days)
    rows = []
    pts = list(legs.itertuples())
    for k in range(1, len(pts)):
        a, b = pts[k - 1], pts[k]
        up = b.kind == "high"
        start, end = a.price, b.price
        if (up and end <= start) or (not up and end >= start):
            continue
        mid = (start + end) / 2
        s0 = int(np.searchsorted(bin_of_bar, b.known_i, side="right"))     # first 5m bar after the leg is known
        if s0 >= len(bars) or s0 == 0:
            continue
        now = c[s0 - 1]                                                    # price when the leg became known
        after = slice(b.i + 1, b.known_i + 1)                              # leg-timeframe candles since its end
        broken = (len(htf_l[after]) and htf_l[after].min() < start) if up else \
                 (len(htf_h[after]) and htf_h[after].max() > start)
        if broken or (up and now <= mid) or (not up and now >= mid):
            continue                                                       # already retraced / start broken
        stop_at = int(np.searchsorted(idx, idx[s0 - 1] + horizon, side="right"))
        seg = slice(s0, min(stop_at, len(bars)))
        touch = np.flatnonzero(l[seg] <= mid) if up else np.flatnonzero(h[seg] >= mid)
        beyond = np.flatnonzero(h[seg] > end) if up else np.flatnonzero(l[seg] < end)
        if not len(touch) or (len(beyond) and beyond[0] <= touch[0]):
            continue                                                       # leg extended first / no event
        e = s0 + int(touch[0])
        if (up and o[e] <= start) or (not up and o[e] >= start):
            continue                                                       # gapped through the start
        # outcome from the event candle on
        end_cut = min(stop_at, len(bars))
        if (up and l[e] <= start) or (not up and h[e] >= start):
            outcome, j = "unclear", e
        else:
            rest = slice(e + 1, end_cut)
            win = np.flatnonzero(h[rest] >= end) if up else np.flatnonzero(l[rest] <= end)
            loss = np.flatnonzero(l[rest] <= start) if up else np.flatnonzero(h[rest] >= start)
            w = win[0] if len(win) else None
            lo = loss[0] if len(loss) else None
            if w is None and lo is None:
                outcome, j = "timeout", end_cut - 1
            elif lo is None or (w is not None and w < lo):
                outcome, j = "end", e + 1 + w
            elif w is None or lo < w:
                outcome, j = "start", e + 1 + lo
            else:
                outcome, j = "unclear", e + 1 + w
        half = abs(end - mid)
        r_timeout = ((c[j] - mid) if up else (mid - c[j])) / half if outcome == "timeout" else np.nan
        cb = int(ctx_bin[e]) - 1                                           # last CLOSED context candle
        cdir = ctx_dir[cb] if cb >= 0 else 0
        # context legs known by now: the last confirmed turning point says which way the context
        # leg is going (after a high: down), and where price is inside the last confirmed leg
        nk = int(np.searchsorted(np.maximum.accumulate(cl_known) if len(cl_known) else cl_known, cb, side="right"))
        leg_ctx, pos = 0, np.nan
        if nk >= 2:
            last_hi, p_end, p_start = cl_high[nk - 1], cl_price[nk - 1], cl_price[nk - 2]
            leg_ctx = -1 if last_hi else 1
            if p_end != p_start:
                pos = (mid - p_start) / (p_end - p_start)
        leg_dir = 1 if up else -1
        rows.append({
            "time": idx[e], "leg_tf": leg_tf, "direction": "up" if up else "down",
            "start": start, "end": end, "mid": mid, "risk_bp": half / mid * 1e4,
            "leg_atr": abs(end - start) / atr[b.i] if atr[b.i] == atr[b.i] and atr[b.i] > 0 else np.nan,
            "leg_candles": int(b.i - a.i), "wait_bars": int(e - s0),
            "context": "with" if cdir == leg_dir else ("against" if cdir else "none"),
            "regular_hours": bool(570 <= minute[e] < 960), "minute": int(minute[e]),
            "daily_leg": "with" if leg_ctx == leg_dir else ("against" if leg_ctx else "none"),
            "daily_pos": pos,
            "outcome": outcome, "bars_to_outcome": int(j - e), "r_timeout": r_timeout,
        })
    cols = ["time", "leg_tf", "direction", "start", "end", "mid", "risk_bp", "leg_atr", "leg_candles", "wait_bars",
            "context", "regular_hours", "minute", "daily_leg", "daily_pos", "outcome", "bars_to_outcome",
            "r_timeout"]
    return pd.DataFrame(rows, columns=cols)


def summarize(ev: pd.DataFrame, cost_bp: float = 1.0) -> pd.DataFrame:
    """Per period and group: events, % that reached the end first (of decided ones), and the average
    result of a with-the-leg trade from 50% in R (risk units), after a round-trip cost of cost_bp."""
    if ev.empty:
        return pd.DataFrame()
    ev = ev.copy()
    t = pd.DatetimeIndex(ev["time"]).tz_localize(None) if pd.DatetimeIndex(ev["time"]).tz is not None \
        else pd.DatetimeIndex(ev["time"])
    ev["period"] = np.where(t >= B_START, "B 2025+", np.where(t >= A_START, "A 2017-24", "before"))
    ev = ev[ev["period"] != "before"]
    r = np.select([ev.outcome == "end", ev.outcome == "start", ev.outcome == "timeout"],
                  [1.0, -1.0, ev["r_timeout"].fillna(0.0)], np.nan)
    ev["R"] = r - cost_bp / ev["risk_bp"]
    rows = []
    for period, p in ev.groupby("period"):
        cuts = {"all": p, "with context": p[p.context == "with"], "against context": p[p.context == "against"],
                "up legs": p[p.direction == "up"], "down legs": p[p.direction == "down"],
                "regular hours": p[p.regular_hours], "outside hours": p[~p.regular_hours]}
        for name, g in cuts.items():
            dec = g[g.outcome.isin(["end", "start"])]
            n = len(dec)
            win = (dec.outcome == "end").mean() if n else np.nan
            rows.append({"period": period, "group": name, "events": len(g), "decided": n,
                         "end first %": win * 100 if n else np.nan,
                         "+/- %": 196 * np.sqrt(win * (1 - win) / n) if n else np.nan,
                         "unclear %": (g.outcome == "unclear").mean() * 100 if len(g) else np.nan,
                         "timeout %": (g.outcome == "timeout").mean() * 100 if len(g) else np.nan,
                         "avg R": g["R"].mean(), "median risk bp": g["risk_bp"].median()})
    return pd.DataFrame(rows).set_index(["period", "group"])


def _prepare(ev: pd.DataFrame, cost_bp: float) -> pd.DataFrame:
    ev = ev.copy()
    t = pd.DatetimeIndex(ev["time"])
    t = t.tz_localize(None) if t.tz is not None else t
    ev["period"] = np.where(t >= B_START, "B", np.where(t >= A_START, "A", "before"))
    ev = ev[ev["period"] != "before"]
    r = np.select([ev.outcome == "end", ev.outcome == "start", ev.outcome == "timeout"],
                  [1.0, -1.0, ev["r_timeout"].fillna(0.0)], np.nan)
    ev["R"] = r - cost_bp / ev["risk_bp"]
    return ev


def breakdown(ev: pd.DataFrame, cost_bp: float = 1.0) -> pd.DataFrame:
    """End-first % and avg R per slice, A vs B. Size/speed boundaries come from period A only."""
    ev = _prepare(ev, cost_bp)
    if ev.empty:
        return pd.DataFrame()
    a = ev[ev.period == "A"]
    q = lambda col: a[col].quantile([1 / 3, 2 / 3]).to_numpy() if len(a) else np.array([np.nan, np.nan])
    sz, sp = q("leg_atr"), q("wait_bars")
    three = lambda v, cuts, names: np.where(v <= cuts[0], names[0], np.where(v <= cuts[1], names[1], names[2]))
    ev["leg size"] = np.where(ev.leg_atr.isna(), "?", three(ev.leg_atr, sz, ("1 small", "2 medium", "3 large")))
    ev["pullback"] = three(ev.wait_bars, sp, ("1 fast", "2 medium", "3 slow"))
    ev["leg length"] = np.where(ev.leg_candles <= 2, "1-2 candles", np.where(ev.leg_candles <= 5, "3-5 candles",
                                                                             "6+ candles"))
    m = ev["minute"]
    ev["time of day"] = np.select([~ev.regular_hours, m < 630, m < 840], ["4 outside hours", "1 first hour",
                                                                          "2 midday"], "3 last 2 hours")
    ev["daily leg"] = ev["daily_leg"]
    d = ev["daily_pos"]
    ev["daily position"] = np.select([d.isna(), d < 0, d < 1 / 3, d < 2 / 3, d <= 1],
                                     ["?", "0 below its start", "1 lower third", "2 middle", "3 upper third"],
                                     "4 beyond its end")
    rows = []
    for dim in ("leg size", "pullback", "leg length", "time of day", "daily leg", "daily position"):
        for val, g in ev.groupby(dim):
            row = {"slice": dim, "value": val}
            for per in ("A", "B"):
                gp = g[g.period == per]
                dec = gp[gp.outcome.isin(["end", "start"])]
                n = len(dec)
                win = (dec.outcome == "end").mean() if n else np.nan
                row[f"{per} n"] = n
                row[f"{per} end first %"] = win * 100 if n else np.nan
                row[f"{per} +/-"] = 196 * np.sqrt(win * (1 - win) / n) if n else np.nan
                row[f"{per} avg R"] = gp["R"].mean() if len(gp) else np.nan
            rows.append(row)
    return pd.DataFrame(rows).set_index(["slice", "value"])


def show_breakdown(b: pd.DataFrame) -> str:
    t = b.copy().astype(object)
    for c in b.columns:
        f = "{:,.0f}" if c.endswith(" n") else ("{:+.3f}" if "avg R" in c else "{:.1f}")
        t[c] = [("" if v != v else f.format(v)) for v in b[c]]
    return t.to_string()


def show(s: pd.DataFrame) -> str:
    fmt = {"events": "{:,.0f}", "decided": "{:,.0f}", "end first %": "{:.1f}", "+/- %": "{:.1f}",
           "unclear %": "{:.1f}", "timeout %": "{:.1f}", "avg R": "{:+.3f}", "median risk bp": "{:.0f}"}
    t = s.copy().astype(object)
    for col, f in fmt.items():
        t[col] = [("" if v != v else f.format(v)) for v in s[col]]
    return t.to_string()


def run(tickers, leg_tf="1h", context_tf="1d", days=5.0, loader=None, progress=print) -> pd.DataFrame:
    if loader is None:
        from .intraday_edges import load_alpaca
        loader = lambda t: dl.load_bars(t, "5m") if t.upper().startswith(("MT5:", "CSV:")) else load_alpaca(t)
    parts = []
    for t in tickers:
        try:
            bars = loader(t)
            ev = events(bars, leg_tf, context_tf, days)
        except Exception as e:
            progress(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        ev.insert(0, "ticker", t)
        progress(f"  {t:8s} {len(ev):6,d} events")
        parts.append(ev)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    opt = {}
    for key, default in (("--leg", "1h"), ("--context", "1d"), ("--days", "5"), ("--cost", "1.0")):
        if key in args:
            i = args.index(key)
            opt[key], args = args[i + 1], args[:i] + args[i + 2:]
        else:
            opt[key] = default
    tickers = args or ETFS
    print(f"Leg events: {opt['--leg']} legs, {opt['--context']} context, outcome within {opt['--days']} days "
          f"(5-minute data; first run downloads history)...")
    ev = run(tickers, opt["--leg"], opt["--context"], float(opt["--days"]))
    if ev.empty:
        print("  No events. Are the Alpaca keys set (Data page)?")
        return
    print()
    print(f"Baseline 50%. 'end first %' = price reached the leg's end before its start (decided events only); "
          f"'+/-' = rough 95% range. avg R = a with-the-leg trade from 50% (1:1), after {opt['--cost']} bp costs.")
    print(show(summarize(ev, float(opt["--cost"]))))
    print()
    print("Breakdown (A = 2017-24, B = 2025+). 'daily leg' = the context timeframe's own candle legs: with = this leg")
    print("went the same way as the context leg in progress; 'daily position' = where 50% sits inside the last")
    print("confirmed context leg (0 = its start, 1 = its end).")
    print(show_breakdown(breakdown(ev, float(opt["--cost"]))))
    path = dl.DATA_DIR / "edges" / "leg_events.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(path, index=False)
    print(f"\n  Every event saved in {path}")


if __name__ == "__main__":
    main()
