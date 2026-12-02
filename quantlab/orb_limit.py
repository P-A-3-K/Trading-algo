"""ORB entries with LIMIT orders instead of stop orders: cheaper fills, but which trades do we get?

    python -m quantlab.orb_limit                    # 11 ETFs (Alpaca 5m), robot's rules
    python -m quantlab.orb_limit --cost 1.9 --saving 0.85

The robot buys a breakout with a STOP order at the range edge: it pays the spread and slippage
on the way in. A LIMIT order at the same edge pays neither (filled at our price), but it can
only fill when price comes BACK to the edge after breaking it (a "retest"). Breakouts that run
straight away never fill - and those are often ORB's best trades (adverse selection).
Entries compared (60-minute range, stop at the other side, target 1R, skip FOMC, flat at the close):
  * stop            : today's robot (first touch of the edge).
  * hybrid 15m      : after the break, a limit at the edge for 15 minutes; not filled -> buy at
                      market at the next candle's open (pays full costs, at a worse price).
  * retest to 12:00 : a limit at the edge until 12:00 New York; not filled -> no trade.
A limit counts as filled only when a candle trades THROUGH it by 0.25 bp (cautious); within the
break candle itself only if that candle CLOSES back through the edge (so the dip came after the
break). A candle that fills the limit and touches the stop counts as stopped (cautious).
Costs per round trip: stop / market entries --cost bp (default 1.9 = what we assumed so far);
limit-filled entries --cost minus --saving (default 0.85 = entry half-spread + entry slippage).
Fixed before testing (docs/RESEARCH_LOG.md, 2026-12-02). Also shown: today's trades split into
"would have been retested within 15 minutes" vs "not" - the direct check for adverse selection.
"""
import sys

import numpy as np
import pandas as pd

from . import orb_narrative as N

RANGE_MIN, RR = 60, 1.0
OPEN, CLOSE = 9 * 60 + 30, 16 * 60
THROUGH = 0.25e-4                 # a limit fills when price trades 0.25 bp through it
HYBRID_WAIT = 15                  # minutes
RETEST_UNTIL = 12 * 60
VARIANTS = ("stop", "hybrid 15m", "retest to 12:00")


def _days(bars: pd.DataFrame):
    """Yield (date, o, h, l, c, minutes) of each regular session (New York), FOMC days skipped."""
    from strategies.orb import fomc_days
    fomc = fomc_days()
    ny = bars.index.tz_convert("America/New_York")
    m = (ny.hour * 60 + ny.minute).to_numpy()
    reg = (m >= OPEN) & (m < CLOSE)
    b, mm = bars[reg], m[reg]
    dates = pd.Index(ny[reg].date)
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    codes, uniq = pd.factorize(dates)
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1, len(codes)]
    for a, z in zip(starts[:-1], starts[1:]):
        d = dates[a]
        if d in fomc:
            continue
        yield d, o[a:z], h[a:z], l[a:z], c[a:z], mm[a:z]


def _manage(o, h, l, c, k, entry, side, stop, fill_kind):
    """Run a trade from candle k (the fill candle) to its exit -> (exit price, why) or None if invalid.
    fill_kind: 'stop' / 'market' (the whole fill candle counts: stop first, then target),
    'limit' (filled on the way back: only the stop can still be hit in that candle)."""
    risk = abs(entry - stop)
    if risk <= 0 or (stop - entry) * side >= 0:
        return None
    target = entry + side * RR * risk
    up = side > 0
    if (up and l[k] <= stop) or (not up and h[k] >= stop):
        return stop, "stop", risk
    if fill_kind != "limit" and ((up and h[k] >= target) or (not up and l[k] <= target)):
        return target, "target", risk
    for i in range(k + 1, len(o)):
        if up:
            if o[i] <= stop: return o[i], "stop", risk
            if l[i] <= stop: return stop, "stop", risk
            if h[i] >= target: return max(o[i], target), "target", risk
        else:
            if o[i] >= stop: return o[i], "stop", risk
            if h[i] >= stop: return stop, "stop", risk
            if l[i] <= target: return min(o[i], target), "target", risk
    return c[-1], "end of day", risk


def trades(bars: pd.DataFrame) -> pd.DataFrame:
    """All variants' trades: one row per day and variant (filled or not)."""
    rows = []
    for d, o, h, l, c, mm in _days(bars):
        step = int(np.median(np.diff(mm))) if len(mm) > 1 else 5
        rng = mm + step <= OPEN + RANGE_MIN
        if not rng.any() or mm[rng][-1] + step != OPEN + RANGE_MIN:
            continue
        hi, lo = h[rng].max(), l[rng].min()
        idx = np.flatnonzero(~rng)
        if hi <= lo or not len(idx):
            continue
        a = idx[0]
        o, h, l, c, mm = o[a:], h[a:], l[a:], c[a:], mm[a:]
        # the break: first candle beyond an edge (both: the edge nearer the open)
        j = next((i for i in range(len(o)) if h[i] > hi or l[i] < lo), None)
        if j is None:
            continue
        up, down = h[j] > hi, l[j] < lo
        side = (1 if abs(o[j] - hi) <= abs(o[j] - lo) else -1) if up and down else (1 if up else -1)
        edge, stop = (hi, lo) if side > 0 else (lo, hi)
        through = edge * (1 - side * THROUGH)                    # price must trade past this to fill a limit

        def limit_fill(until_min):
            """First candle (from the break candle on) whose trading fills a limit at the edge."""
            if (side > 0 and c[j] < through) or (side < 0 and c[j] > through):
                return j, edge
            for i in range(j + 1, len(o)):
                if mm[i] >= until_min:
                    return None
                if (side > 0 and l[i] < through) or (side < 0 and h[i] > through):
                    px = min(o[i], edge) if side > 0 else max(o[i], edge)
                    return i, px
            return None

        res = {}
        # 1. stop (today's robot)
        e = max(o[j], hi) if side > 0 else min(o[j], lo)
        res["stop"] = (j, e, "stop")
        # 2. hybrid: limit for 15 minutes after the break candle, else market at the next open
        wait_end = mm[j] + step + HYBRID_WAIT
        f = limit_fill(wait_end)
        if f:
            res["hybrid 15m"] = (f[0], f[1], "limit")
        else:
            k = next((i for i in range(j + 1, len(o)) if mm[i] >= wait_end), None)
            if k is not None:
                res["hybrid 15m"] = (k, o[k], "market")
        # 3. retest only, until 12:00
        f = limit_fill(RETEST_UNTIL)
        if f:
            res["retest to 12:00"] = (f[0], f[1], "limit")
        retested_15 = limit_fill(wait_end) is not None
        for v in VARIANTS:
            row = {"day": pd.Timestamp(d), "variant": v, "side": side, "retested 15m": retested_15,
                   "filled": v in res}
            if v in res:
                k, entry, kind = res[v]
                out = _manage(o, h, l, c, k, entry, side, stop, kind)
                if out is None:
                    row["filled"] = False
                else:
                    px, why, risk = out
                    row.update({"entry": entry, "exit": px, "why": why, "kind": kind,
                                "size": min(1.0, 0.01 / (risk / entry)),
                                "gross_bp": side * (px / entry - 1) * 1e4})
            rows.append(row)
    T = pd.DataFrame(rows)
    if len(T):
        T["period"] = np.where(T["day"] >= N.B_START, "B", np.where(T["day"] >= N.A_START, "A", "-"))
        T = T[T["period"] != "-"]
    return T


def net_bp(T: pd.DataFrame, cost: float, saving: float) -> pd.Series:
    return T["gross_bp"] - np.where(T["kind"] == "limit", cost - saving, cost)


def summary(T: pd.DataFrame, cost: float, saving: float) -> pd.DataFrame:
    base_days = T[(T.variant == "stop") & T.filled].groupby("period").size()
    rows = []
    for v in VARIANTS:
        for per in ("A", "B"):
            g = T[(T.variant == v) & T.filled & (T.period == per)]
            n = len(g)
            nb = net_bp(g, cost, saving) if n else pd.Series(dtype=float)
            rows.append({"entry": v, "period": per, "trades": n, "kept %": n / base_days.get(per, np.nan) * 100,
                         "limit fills %": (g["kind"] == "limit").mean() * 100 if n else np.nan,
                         "win %": (g.gross_bp > 0).mean() * 100 if n else np.nan,
                         "edge bp (gross)": g.gross_bp.mean() if n else np.nan,
                         "+/-": 1.96 * g.gross_bp.std() / np.sqrt(n) if n > 1 else np.nan,
                         "cost bp": (g.gross_bp - nb).mean() if n else np.nan,
                         "net bp": nb.mean() if n else np.nan})
    return pd.DataFrame(rows).set_index(["entry", "period"])


def adverse(T: pd.DataFrame) -> pd.DataFrame:
    """Today's (stop) trades: were the ones a limit would have caught (retested within 15 min) worse?"""
    g = T[(T.variant == "stop") & T.filled]
    rows = []
    for name, m in (("retested within 15 min (a limit fills)", g["retested 15m"]),
                    ("ran away (a limit misses)", ~g["retested 15m"])):
        for per in ("A", "B"):
            x = g[m & (g.period == per)]
            rows.append({"today's trades": name, "period": per, "share %": len(x) / max(1, (g.period == per).sum()) * 100,
                         "edge bp (gross)": x.gross_bp.mean(),
                         "+/-": 1.96 * x.gross_bp.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan})
    return pd.DataFrame(rows).set_index(["today's trades", "period"])


def daily(T: pd.DataFrame, variant: str, cost: float, saving: float) -> pd.Series:
    g = T[(T.variant == variant) & T.filled]
    r = g["size"] * net_bp(g, cost, saving) / 1e4
    return r.groupby(pd.DatetimeIndex(g["day"])).sum()


def compare(all_T: dict, cost: float, saving: float) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        rows.append({"entry": v, **N.portfolio({t: daily(T, v, cost, saving) for t, T in all_T.items()})})
    return pd.DataFrame(rows).set_index("entry")


def show(df: pd.DataFrame) -> str:
    t = df.copy().astype(object)
    for col in df.columns:
        if col.startswith("sharpe"):
            f = "{:.2f}"
        elif col.startswith(("return", "worst")):
            t[col] = [("" if v != v else f"{v * 100:.1f}%") for v in df[col]]
            continue
        elif col == "trades":
            f = "{:,.0f}"
        elif "bp" in col or col == "+/-":
            f = "{:+.2f}" if "bp" in col else "{:.2f}"
        else:
            f = "{:.0f}"
        t[col] = [("" if v != v else f.format(v)) for v in df[col]]
    return t.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost, saving = 1.9, 0.85
    for flag in ("--cost", "--saving"):
        if flag in args:
            i = args.index(flag)
            if flag == "--cost":
                cost = float(args[i + 1])
            else:
                saving = float(args[i + 1])
            args = args[:i] + args[i + 2:]
    from .intraday_edges import load_alpaca
    all_T = {}
    for t in [a.upper() for a in args] or N.ETFS:
        try:
            T = trades(load_alpaca(t))
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        all_T[t] = T
        s = T[T.variant == "stop"].filled.sum()
        r = T[(T.variant == "retest to 12:00")].filled.sum()
        print(f"  {t:5s} {s:5,d} breakout days; a retest limit fills {r / max(1, s):.0%} of them", flush=True)
    if not all_T:
        return
    print(f"\nCosts per round trip: stop / market entry {cost:g} bp, limit entry {cost - saving:g} bp. "
          "A = 2017-24, B = 2025+. Edge per trade in bp of the position.")
    groups = [("ALL MARKETS", list(all_T))]
    ours = [t for t in N.PORTFOLIO if t in all_T]
    if ours and len(ours) < len(all_T):
        groups.append(("OUR 3 MARKETS (EWG, QQQ, GLD)", ours))
    for title, names in groups:
        T = pd.concat([all_T[t] for t in names], ignore_index=True)
        print(f"\n{title}: adverse selection check (today's stop-order trades)\n" + show(adverse(T)))
        print(f"\n{title}: per trade\n" + show(summary(T, cost, saving)))
        print(f"\n{title}: portfolio (10% volatility in A)\n" + show(compare({t: all_T[t] for t in names}, cost, saving)))


if __name__ == "__main__":
    main()
