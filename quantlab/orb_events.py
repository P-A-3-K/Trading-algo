"""ORB on macro event days: does our opening range breakout behave differently on FOMC, CPI and
jobs-report days?

    python -m quantlab.orb_events                    # 11 ETFs, 60-minute range
    python -m quantlab.orb_events --cost 1.0

Same ORB as everywhere (60-minute range, no target, US session, flat by the close), on the ETFs
from Alpaca. Each trade is labelled by its day:
  * FOMC day   - the decision comes at 14:00 New York, IN the middle of the trade
  * CPI day / NFP day - released at 8:30 New York, BEFORE the open (the range already contains it)
  * day after FOMC
  * normal day - none of the above
Per group: trades, win rate, edge per trade in bp of the position (+/- rough 95% range), net after
--cost, in A = 2017-2024 and B = 2025-today; for all 11 markets and for EWG + QQQ + GLD.
The question: should the robot skip (or prefer) any of these days? Event dates: events/ (see
events/README.md; CPI/NFP need `python -m quantlab.events import-bls ...` first).
"""
import sys

import numpy as np
import pandas as pd

from . import events as EV

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "EWG", "EWJ", "GLD", "SLV", "USO", "FXE", "FXY"]
PORTFOLIO = ["EWG", "QQQ", "GLD"]


def orb_trades(bars: pd.DataFrame, range_minutes: int = 60) -> pd.DataFrame:
    from . import strategies
    out = strategies.get("OpeningRangeBreakout")(range_minutes=range_minutes, rr=0.0).run(bars)
    rows = [{"time": t.entry_date, "side": t.side, "gross_bp": t.side * (t.exit_price / t.entry_price - 1) * 1e4}
            for t in (out.trades or []) if t.exit_price is not None]
    T = pd.DataFrame(rows, columns=["time", "side", "gross_bp"])
    if len(T):
        T["day"] = pd.to_datetime(pd.DatetimeIndex(T["time"]).tz_convert("America/New_York").date)
    return T


def label_days(T: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Add one 'day type' per trade: FOMC day, day after FOMC, CPI day, NFP day, or normal day."""
    T = T.copy()
    fomc = set(ev.loc[ev.event.str.startswith("FOMC"), "date"])
    cpi = set(ev.loc[ev.event == "CPI", "date"])
    nfp = set(ev.loc[ev.event == "NFP", "date"])
    bdays = pd.DatetimeIndex(sorted(fomc))
    after = set(bdays + pd.offsets.BDay(1))
    day = T["day"]
    T["fomc"], T["cpi"], T["nfp"] = day.isin(fomc), day.isin(cpi), day.isin(nfp)
    T["after_fomc"] = day.isin(after)
    T["day type"] = np.select([T.fomc, T.cpi, T.nfp, T.after_fomc],
                              ["FOMC day", "CPI day", "NFP day", "day after FOMC"], "normal day")
    return T


def summarize(T: pd.DataFrame, cost_bp: float = 1.0) -> pd.DataFrame:
    T = T.copy()
    T["period"] = np.where(T.day >= B_START, "B", np.where(T.day >= A_START, "A", "-"))
    T = T[T.period != "-"]
    rows = []
    groups = [("all days", T.index == T.index), ("normal day", T["day type"] == "normal day"),
              ("FOMC day", T.fomc), ("day after FOMC", T.after_fomc), ("CPI day", T.cpi), ("NFP day", T.nfp),
              ("any event day", T.fomc | T.cpi | T.nfp)]
    for name, m in groups:
        row = {"day type": name}
        for per in ("A", "B"):
            g = T[m & (T.period == per)]
            n = len(g)
            row[f"{per} trades"] = n
            row[f"{per} win %"] = (g.gross_bp > 0).mean() * 100 if n else np.nan
            row[f"{per} edge bp"] = g.gross_bp.mean() if n else np.nan
            row[f"{per} +/-"] = 1.96 * g.gross_bp.std() / np.sqrt(n) if n > 1 else np.nan
            row[f"{per} net bp"] = g.gross_bp.mean() - cost_bp if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("day type")


def show(s: pd.DataFrame) -> str:
    t = s.copy().astype(object)
    for c in s.columns:
        f = "{:,.0f}" if c.endswith("trades") else ("{:+.2f}" if "bp" in c else "{:.1f}")
        t[c] = [("" if v != v else f.format(v)) for v in s[c]]
    return t.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost = 1.0
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    ev = EV.load()
    have = sorted(set(ev.event))
    print(f"Event calendars loaded: {', '.join(have) or 'none'}"
          + ("" if {"CPI", "NFP"} <= set(have) else
             "  (CPI/NFP missing: python -m quantlab.events import-bls cpi.htm empsit.htm)"))
    from .intraday_edges import load_alpaca
    parts = []
    for t in [a for a in args if not a.startswith("--")] or ETFS:
        try:
            T = orb_trades(load_alpaca(t))
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        T.insert(0, "ticker", t)
        print(f"  {t:6s} {len(T):6,d} ORB trades", flush=True)
        parts.append(T)
    if not parts:
        return
    T = label_days(pd.concat(parts, ignore_index=True), ev)
    head = (f"ORB 60-minute range. Edge per trade in bp of the position, before costs; net = after {cost} bp. "
            f"+/- = rough 95% range. A = 2017-24, B = 2025+.")
    print()
    print(head + "\n\nALL MARKETS\n" + show(summarize(T, cost)))
    print("\nOUR 3 MARKETS (EWG, QQQ, GLD)\n" + show(summarize(T[T.ticker.isin(PORTFOLIO)], cost)))


if __name__ == "__main__":
    main()
