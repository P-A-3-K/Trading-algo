"""Narrative test: grind -> sweep of the higher-timeframe high/low -> fast flip. Does it predict?

    python -m quantlab.narrative                              # 11 ETFs, 15m legs inside 4h legs
    python -m quantlab.narrative SPY QQQ --ltf 5m --htf 1h --days 2
    python -m quantlab.narrative MT5:US100.cash --ltf 15m --htf 4h

The story (bearish; bullish is the mirror image), with candle legs (strategies/candle_legs.py)
on two timeframes, everything as it was KNOWN at each moment:
  * Entry moment: a lower-timeframe (LTF) candle CLOSES below the last confirmed LTF low (the
    low that started the last up leg): the grind's structure breaks ("change of character").
  * Sweep: the HTF leg in progress is going UP (the last confirmed HTF point is a low), and the last
    LTF high went above the HTF high before that low: the first LTF high to do so.
  * Grind: price got there from the last confirmed HTF low in >= 3 LTF up legs that overlap: the
    approach's efficiency (net move / distance travelled by its legs) is below 0.5.
  * Fast flip: the drop from that high to the break moves >= 2x faster (price per candle) than
    the approach did.
Trade: short at the break candle's close, stop at the sweep high, target the same distance below
(1:1). Outcome on 5-minute candles: target first ("win"), stop first ("loss"), "unclear" (both
in one 5m candle), "timeout" (neither within --days). EVERY break is recorded, so the narrative
can be compared with plain breaks. A = 2017-2024, B = 2025-today. Saved in data/edges/narrative.csv.
"""
import sys

import numpy as np
import pandas as pd

from . import download as dl

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "EWG", "EWJ", "GLD", "SLV", "USO", "FXE", "FXY"]
GRIND_LEGS = 3            # at least this many LTF legs in the approach...
GRIND_EFFICIENCY = 0.5    # ...that overlap: net move / distance travelled by the legs below this
FAST_RATIO = 2.0          # the flip moves at least this many times faster (price per candle) than the approach


def _known_count(known: np.ndarray, n_candles: int, last_run_end: np.ndarray) -> np.ndarray:
    """known_i with not-yet-confirmed points (their run hasn't ended) pushed beyond the data."""
    k = np.where(last_run_end + 1 < n_candles, known, n_candles + 10)
    return np.maximum.accumulate(k) if len(k) else k


def events(bars: pd.DataFrame, ltf: str = "15m", htf: str = "4h", days: float = 2.0) -> pd.DataFrame:
    from strategies.candle_legs import candle_legs
    from .mtf import frame
    lt, lt_bin, lt_end = frame(bars, ltf)
    ht, _, ht_end = frame(bars, htf)
    if len(lt) >= len(bars) and ltf != "5m":
        raise ValueError(f"--ltf {ltf} must not be finer than the data")
    if len(ht) >= len(lt):
        raise ValueError("--htf must be a higher timeframe than --ltf")
    L, H = candle_legs(lt), candle_legs(ht)
    Lk = _known_count(L["known_i"].to_numpy(), len(lt), L["run_end"].to_numpy())
    Hk = _known_count(H["known_i"].to_numpy(), len(ht), H["run_end"].to_numpy())
    Li, Lp, Lhigh = L["i"].to_numpy(), L["price"].to_numpy(float), (L["kind"] == "high").to_numpy()
    Hp, Hhigh, Hi = H["price"].to_numpy(float), (H["kind"] == "high").to_numpy(), H["i"].to_numpy()
    # per number of known HTF points: the last HTF high/low price and the LTF candle where it happened
    last_hi_p, last_lo_p, last_hi_t, last_lo_t = [np.nan], [np.nan], [-1], [-1]
    last_is_high = [None]                           # kind of the latest known HTF point
    lt_start = lt.index
    for k in range(len(H)):
        t_ltf = int(np.searchsorted(lt_start, ht.index[Hi[k]], side="left"))
        last_hi_p.append(Hp[k] if Hhigh[k] else last_hi_p[-1]); last_hi_t.append(t_ltf if Hhigh[k] else last_hi_t[-1])
        last_lo_p.append(Hp[k] if not Hhigh[k] else last_lo_p[-1]); last_lo_t.append(t_ltf if not Hhigh[k] else last_lo_t[-1])
        last_is_high.append(bool(Hhigh[k]))
    lo_, hi_, cl_ = (lt[c].to_numpy(float) for c in ("low", "high", "close"))
    vol = lt["volume"].to_numpy(float)
    h5, l5 = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    c5 = bars["close"].to_numpy(float)
    idx5 = bars.index
    horizon = pd.Timedelta(days=days)
    # HTF candles closed by the end of each LTF candle
    ht_closed = np.searchsorted(ht_end, lt_end, side="right") - 1
    high_pts = Li[Lhigh]
    low_pts = Li[~Lhigh]
    rows, used = [], set()
    nL = 0
    for t in range(len(lt)):
        while nL < len(L) and Lk[nL] <= t:
            nL += 1
        if nL < 2:
            continue
        nH = int(np.searchsorted(Hk, ht_closed[t], side="right"))
        a, b = nL - 2, nL - 1                       # the last two known LTF points
        for side in (-1, 1):                        # -1: bearish (break below), +1: bullish (break above)
            # bearish needs ... low (a) -> high (b); bullish needs high (a) -> low (b)
            if (side < 0 and not (Lhigh[b] and not Lhigh[a])) or (side > 0 and not (Lhigh[a] and not Lhigh[b])):
                continue
            level, extreme = Lp[a], Lp[b]           # the structure level to break, and the sweep extreme
            broke = cl_[t] < level if side < 0 else cl_[t] > level
            if not broke or (b, side) in used:
                continue
            used.add((b, side))
            entry = cl_[t]
            risk = (extreme - entry) if side < 0 else (entry - extreme)
            if risk <= 0:
                continue
            # the HTF level and the sweep
            ref = last_hi_p[nH] if side < 0 else last_lo_p[nH]
            ref_t = last_lo_t[nH] if side < 0 else last_hi_t[nH]       # where the approach started
            # the HTF leg in progress must be heading INTO the level (bearish: last HTF point is a low)
            heading = last_is_high[nH] is not None and (last_is_high[nH] is (side > 0))
            swept = heading and ref == ref and ((extreme > ref) if side < 0 else (extreme < ref))
            if swept:                               # the first LTF extreme beyond the HTF level?
                same = Lhigh == (side < 0)
                prev = np.flatnonzero(same[:b])
                prev_ext = Lp[prev[-1]] if len(prev) else np.nan
                first = not (prev_ext == prev_ext and Li[prev[-1]] >= max(ref_t, 0) and
                             ((prev_ext > ref) if side < 0 else (prev_ext < ref)))
                swept = bool(first)
            # the approach: from the last HTF low (bearish) to the sweep extreme, in LTF legs
            start_p = last_lo_p[nH] if side < 0 else last_hi_p[nH]
            pts = high_pts if side < 0 else low_pts
            grind_legs = int(np.sum((pts >= max(ref_t, 0)) & (pts <= Li[b]))) if ref_t >= 0 else 0
            inside = np.flatnonzero((Li >= max(ref_t, 0)) & (np.arange(len(Li)) <= b)) if ref_t >= 0 else []
            path = np.r_[start_p, Lp[inside]] if len(inside) else np.array([])
            travelled = np.abs(np.diff(path)).sum() if len(path) > 1 else np.nan
            eff = abs(extreme - start_p) / travelled if travelled == travelled and travelled > 0 else np.nan
            approach_speed = abs(extreme - start_p) / max(1, Li[b] - ref_t) if ref_t >= 0 else np.nan
            flip_speed = abs(extreme - entry) / max(1, t - Li[b] + 1)
            speed_ratio = flip_speed / approach_speed if approach_speed and approach_speed == approach_speed else np.nan
            grind = heading and grind_legs >= GRIND_LEGS and eff == eff and eff < GRIND_EFFICIENCY
            fast = speed_ratio == speed_ratio and speed_ratio >= FAST_RATIO
            vol_ratio = (vol[Li[b]:t + 1].mean() / vol[Li[a]:Li[b] + 1].mean()) if vol[Li[a]:Li[b] + 1].mean() > 0 else np.nan
            # outcome on 5-minute bars after this LTF candle closes
            s0 = int(np.searchsorted(lt_bin, t, side="right"))
            if s0 >= len(bars):
                continue
            stop_at = min(int(np.searchsorted(idx5, idx5[s0 - 1] + horizon, side="right")), len(bars))
            target = entry - risk if side < 0 else entry + risk
            seg = slice(s0, stop_at)
            win = np.flatnonzero(l5[seg] <= target) if side < 0 else np.flatnonzero(h5[seg] >= target)
            loss = np.flatnonzero(h5[seg] >= extreme) if side < 0 else np.flatnonzero(l5[seg] <= extreme)
            w = win[0] if len(win) else None
            lo = loss[0] if len(loss) else None
            if w is None and lo is None:
                outcome, j = "timeout", stop_at - 1
            elif lo is None or (w is not None and w < lo):
                outcome, j = "win", s0 + w
            elif w is None or lo < w:
                outcome, j = "loss", s0 + lo
            else:
                outcome, j = "unclear", s0 + w
            r_to = ((entry - c5[j]) if side < 0 else (c5[j] - entry)) / risk if outcome == "timeout" else np.nan
            rows.append({"time": idx5[s0 - 1], "side": "short" if side < 0 else "long", "entry": entry,
                         "stop": extreme, "target": target, "risk_bp": risk / entry * 1e4,
                         "swept": swept, "grind_legs": grind_legs, "efficiency": eff, "grind": bool(grind),
                         "speed_ratio": speed_ratio, "fast": bool(fast), "vol_ratio": vol_ratio,
                         "narrative": bool(swept and grind and fast),
                         "outcome": outcome, "bars_to_outcome": int(j - s0 + 1), "r_timeout": r_to})
    cols = ["time", "side", "entry", "stop", "target", "risk_bp", "swept", "grind_legs", "efficiency", "grind",
            "speed_ratio", "fast", "vol_ratio",
            "narrative", "outcome", "bars_to_outcome", "r_timeout"]
    return pd.DataFrame(rows, columns=cols)


def summarize(ev: pd.DataFrame, cost_bp: float = 1.0) -> pd.DataFrame:
    if ev.empty:
        return pd.DataFrame()
    ev = ev.copy()
    t = pd.DatetimeIndex(ev["time"])
    t = t.tz_localize(None) if t.tz is not None else t
    ev["period"] = np.where(t >= B_START, "B", np.where(t >= A_START, "A", "before"))
    ev = ev[ev.period != "before"]
    r = np.select([ev.outcome == "win", ev.outcome == "loss", ev.outcome == "timeout"],
                  [1.0, -1.0, ev["r_timeout"].fillna(0.0)], np.nan)
    ev["R"] = r - cost_bp / ev["risk_bp"]
    ev["fade R"] = -r - cost_bp / ev["risk_bp"]        # the opposite trade: same levels, other side
    t5 = pd.DatetimeIndex(ev["time"])
    t5 = t5.tz_convert("America/New_York") if t5.tz is not None else t5
    decided_at = t5.hour * 60 + t5.minute + 5           # the break candle closes at the end of this 5m bar
    rth = np.asarray((decided_at >= 9 * 60 + 35) & (decided_at <= 15 * 60 + 45))
    g = ev.grind
    cuts = {"1 every break (baseline)": ev.index == ev.index,
            "1a every break, regular hours": rth, "1b every break, outside hours": ~rth,
            "1c regular hours, breaks down": rth & (ev.side == "short").to_numpy(),
            "1d regular hours, breaks up": rth & (ev.side == "long").to_numpy(),
            "2 no sweep": ~ev.swept, "3 sweep": ev.swept,
            "4 sweep + grind": ev.swept & g, "5 sweep + fast flip": ev.swept & ev.fast,
            "5b grind + fast, no sweep": ~ev.swept & g & ev.fast,
            "6 FULL NARRATIVE": ev.narrative, "7 narrative, shorts": ev.narrative & (ev.side == "short"),
            "8 narrative, longs": ev.narrative & (ev.side == "long")}
    rows = []
    for name, m in cuts.items():
        row = {"group": name}
        for per in ("A", "B"):
            gp = ev[m & (ev.period == per)]
            dec = gp[gp.outcome.isin(["win", "loss"])]
            n = len(dec)
            p = (dec.outcome == "win").mean() if n else np.nan
            row[f"{per} n"] = n
            row[f"{per} win %"] = p * 100 if n else np.nan
            row[f"{per} +/-"] = 196 * np.sqrt(p * (1 - p) / n) if n else np.nan
            row[f"{per} avg R"] = gp["R"].mean() if len(gp) else np.nan
            row[f"{per} fade R"] = gp["fade R"].mean() if len(gp) else np.nan
            row[f"{per} risk bp"] = gp["risk_bp"].median() if len(gp) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def show(s: pd.DataFrame) -> str:
    t = s.copy().astype(object)
    for c in s.columns:
        f = "{:,.0f}" if c.endswith(" n") or "risk" in c else ("{:+.3f}" if c.endswith(" R") else "{:.1f}")
        t[c] = [("" if v != v else f.format(v)) for v in s[c]]
    return t.to_string()


def run(tickers, ltf="15m", htf="4h", days=2.0, loader=None, progress=print) -> pd.DataFrame:
    if loader is None:
        from .intraday_edges import load_alpaca
        loader = lambda t: dl.load_bars(t, "5m") if t.upper().startswith(("MT5:", "CSV:")) else load_alpaca(t)
    parts = []
    for t in tickers:
        try:
            ev = events(loader(t), ltf, htf, days)
        except Exception as e:
            progress(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        ev.insert(0, "ticker", t)
        progress(f"  {t:8s} {len(ev):6,d} breaks, {int(ev.narrative.sum()):5,d} full narratives")
        parts.append(ev)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    opt = {}
    for key, default in (("--ltf", "15m"), ("--htf", "4h"), ("--days", "2"), ("--cost", "1.0")):
        if key in args:
            i = args.index(key)
            opt[key], args = args[i + 1], args[:i] + args[i + 2:]
        else:
            opt[key] = default
    print(f"Narrative test: {opt['--ltf']} legs inside {opt['--htf']} legs, outcome within {opt['--days']} days...")
    ev = run(args or ETFS, opt["--ltf"], opt["--htf"], float(opt["--days"]))
    if ev.empty:
        print("  No events. Are the Alpaca keys set (Data page)?")
        return
    print()
    print(f"Trade at each break of structure: stop at the last extreme, 1:1 target. win % of decided trades "
          f"(baseline ~50%); avg R after {opt['--cost']} bp costs.\n'fade R' = the opposite trade (enter against "
          f"the break, target the last extreme, same distance stop), after the same costs. A = 2017-24, B = 2025+. "
          f"Regular hours = decided 9:35-15:45 New York.")
    print(show(summarize(ev, float(opt["--cost"]))))
    path = dl.DATA_DIR / "edges" / "narrative.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(path, index=False)
    print(f"\n  Every break saved in {path}")


if __name__ == "__main__":
    main()
