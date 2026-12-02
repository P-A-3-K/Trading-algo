"""ORB: get out when the breakout comes back to the range edge soon after the entry?

    python -m quantlab.orb_retest_exit          # 11 ETFs (Alpaca 5m), robot's rules, cost 1.9 bp

Why: the limit-order test (quantlab/orb_limit.py) showed ORB's whole edge comes from the ~quarter
of breakouts that never look back (+18-23 bp per trade); the ~three quarters that come back to the
range edge within 15 minutes lose a little (-1 to -2 bp). So: after the stop-order entry, put a
protective stop just back through the edge (0.25 bp past it) for the first 15 minutes; if it is
hit, the trade ends near break-even instead of riding to the far stop or the close.
Exits compared (entry always today's stop order; 60m range, target 1R, skip FOMC):
  * today                 : stop at the far side of the range, target 1R, flat at the close
  * retest exit 15m, 1 bp : as today, plus an edge stop 1 bp beyond the range edge, placed when the
                            entry candle CLOSES and kept for the next 15 minutes
  * retest exit 15m, 2 bp : the same with a 2 bp buffer
  * edge stop all day 1 bp: the edge stop never goes away (reference: a very tight stop)
Version 2 (2026-12-02): the first version put the edge stop only 0.25 bp from the entry - inside
FTMO's spread (US100 ~0.5 bp, gold ~0.9 bp), so it could not work in reality - and judged the entry
candle optimistically. Now: buffers outside the spread; the edge stop starts at the entry candle's
close (if that close is already through it: out at the next candle's open), exactly what a robot
can do; a candle touching both the edge stop and the target counts as the edge stop.
Costs: every trade pays --cost bp per round trip (one entry, one exit, whatever the exit).
The portfolio table also shows the leverage its 10%-volatility scaling assumes ("x today's size").
"""
import sys

import numpy as np
import pandas as pd

from . import orb_limit as L
from . import orb_narrative as N

WINDOW = 15
SETUPS = {"today": (None, 0.0), "retest exit 15m, 1 bp": (WINDOW, 1e-4), "retest exit 15m, 2 bp": (WINDOW, 2e-4),
          "edge stop all day 1 bp": (10 ** 6, 1e-4)}
VARIANTS = tuple(SETUPS)


def _run(o, h, l, c, mm, j, entry, side, stop, edge_stop, until):
    """Manage from the entry candle j; the edge stop is active for candles starting before `until`."""
    risk = abs(entry - stop)
    if risk <= 0 or (stop - entry) * side >= 0:
        return None
    target = entry + side * L.RR * risk
    up = side > 0
    # entry candle: far stop first (cautious), then the target; the edge stop isn't placed yet
    if (up and l[j] <= stop) or (not up and h[j] >= stop):
        return stop, "stop", risk
    if (up and h[j] >= target) or (not up and l[j] <= target):
        return target, "target", risk
    # the edge stop is placed at the entry candle's close; already through it -> out at the next open
    out_now = until > mm[j] and ((up and c[j] <= edge_stop) or (not up and c[j] >= edge_stop))
    for i in range(j + 1, len(o)):
        if out_now:
            return o[i], "retest exit", risk
        live = mm[i] < until
        if up:
            if o[i] <= stop: return o[i], "stop", risk
            if l[i] <= stop: return stop, "stop", risk
            if live and o[i] <= edge_stop: return o[i], "retest exit", risk
            if live and l[i] <= edge_stop: return edge_stop, "retest exit", risk
            if h[i] >= target: return max(o[i], target), "target", risk
        else:
            if o[i] >= stop: return o[i], "stop", risk
            if h[i] >= stop: return stop, "stop", risk
            if live and o[i] >= edge_stop: return o[i], "retest exit", risk
            if live and h[i] >= edge_stop: return edge_stop, "retest exit", risk
            if l[i] <= target: return min(o[i], target), "target", risk
    return c[-1], "end of day", risk


def trades(bars: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, o, h, l, c, mm in L._days(bars):
        step = int(np.median(np.diff(mm))) if len(mm) > 1 else 5
        rng = mm + step <= L.OPEN + L.RANGE_MIN
        if not rng.any() or mm[rng][-1] + step != L.OPEN + L.RANGE_MIN:
            continue
        hi, lo = h[rng].max(), l[rng].min()
        idx = np.flatnonzero(~rng)
        if hi <= lo or not len(idx):
            continue
        a = idx[0]
        o, h, l, c, mm = o[a:], h[a:], l[a:], c[a:], mm[a:]
        j = next((i for i in range(len(o)) if h[i] > hi or l[i] < lo), None)
        if j is None:
            continue
        up, down = h[j] > hi, l[j] < lo
        side = (1 if abs(o[j] - hi) <= abs(o[j] - lo) else -1) if up and down else (1 if up else -1)
        edge, stop = (hi, lo) if side > 0 else (lo, hi)
        entry = max(o[j], hi) if side > 0 else min(o[j], lo)
        for v, (window, buffer) in SETUPS.items():
            until = -1 if window is None else mm[j] + step + window
            out = _run(o, h, l, c, mm, j, entry, side, stop, edge * (1 - side * buffer), until)
            if out is None:
                continue
            px, why, risk = out
            rows.append({"day": pd.Timestamp(d), "variant": v, "side": side, "entry": entry, "exit": px, "why": why,
                         "size": min(1.0, 0.01 / (risk / entry)), "gross_bp": side * (px / entry - 1) * 1e4})
    T = pd.DataFrame(rows)
    if len(T):
        T["period"] = np.where(T["day"] >= N.B_START, "B", np.where(T["day"] >= N.A_START, "A", "-"))
        T = T[T["period"] != "-"]
    return T


def summary(T: pd.DataFrame, cost: float) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        for per in ("A", "B"):
            g = T[(T.variant == v) & (T.period == per)]
            n = len(g)
            rows.append({"exit": v, "period": per, "trades": n,
                         "retest exits %": (g.why == "retest exit").mean() * 100 if n else np.nan,
                         "targets %": (g.why == "target").mean() * 100 if n else np.nan,
                         "win %": (g.gross_bp > 0).mean() * 100 if n else np.nan,
                         "edge bp (gross)": g.gross_bp.mean() if n else np.nan,
                         "+/-": 1.96 * g.gross_bp.std() / np.sqrt(n) if n > 1 else np.nan,
                         "net bp": g.gross_bp.mean() - cost if n else np.nan})
    return pd.DataFrame(rows).set_index(["exit", "period"])


def daily(T: pd.DataFrame, variant: str, cost: float) -> pd.Series:
    g = T[T.variant == variant]
    r = g["size"] * (g["gross_bp"] - cost) / 1e4
    return r.groupby(pd.DatetimeIndex(g["day"])).sum()


def leverage(legs: dict) -> float:
    """The scale factor N.portfolio applies to reach 10% volatility in A (same equal-risk weights)."""
    df = pd.DataFrame(legs).sort_index().fillna(0.0)
    df = df[df.index >= N.A_START]
    a = df[df.index < N.B_START]
    w = 1 / a.std().replace(0, np.nan)
    w = (w / w.sum()).fillna(0)
    sd = (a * w).sum(axis=1).std() * np.sqrt(252)
    return float(N.TARGET_VOL / sd) if sd > 0 else np.nan


def compare(all_T: dict, cost: float) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        legs = {t: daily(T, v, cost) for t, T in all_T.items()}
        rows.append({"exit": v, **N.portfolio(legs), "x today's size": leverage(legs) / leverage(
            {t: daily(T, "today", cost) for t, T in all_T.items()})})
    return pd.DataFrame(rows).set_index("exit")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost = 1.9
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    from .intraday_edges import load_alpaca
    all_T = {}
    for t in [a.upper() for a in args] or N.ETFS:
        try:
            T = trades(load_alpaca(t))
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        all_T[t] = T
        x = T[T.variant == "retest exit 15m, 1 bp"]
        print(f"  {t:5s} {len(x):5,d} trades; retest exit in the first 15 min: {(x.why == 'retest exit').mean():.0%}",
              flush=True)
    if not all_T:
        return
    print(f"\nCost {cost:g} bp per round trip on every trade. A = 2017-24, B = 2025+. Edge per trade in bp of the position.")
    groups = [("ALL MARKETS", list(all_T))]
    ours = [t for t in N.PORTFOLIO if t in all_T]
    if ours and len(ours) < len(all_T):
        groups.append(("OUR 3 MARKETS (EWG, QQQ, GLD)", ours))
    for title, names in groups:
        T = pd.concat([all_T[t] for t in names], ignore_index=True)
        print(f"\n{title}: per trade\n" + L.show(summary(T, cost)))
        print(f"\n{title}: portfolio (10% volatility in A)\n" + L.show(compare({t: all_T[t] for t in names}, cost)))


if __name__ == "__main__":
    main()
