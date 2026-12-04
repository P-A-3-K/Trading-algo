"""ORB by calendar: are some days (holidays, weekdays, expiries, month ends...) worse for the robot?

    python -m quantlab.orb_calendar                 # 11 ETFs (Alpaca 5m), the robot's trades
    python -m quantlab.orb_calendar EWG QQQ GLD     # only these

Every robot trade (60m range, target 1R, skip FOMC, no entries after 14:00 New York) is labelled with
calendar facts about its day (New York exchange calendar):
  * weekday;  * day BEFORE / AFTER an exchange holiday;  * early-close day (13:00);
  * Christmas - New Year (24 Dec - 2 Jan);  * monthly options expiry (3rd Friday);
  * quarterly expiry (3rd Friday of Mar / Jun / Sep / Dec);  * first / last trading day of the month;
  * summer (July - August);  * December.
For each bucket: trades, edge per trade (bp of the position, before costs; costs are the same for every
bucket), and the DIFFERENCE to all other trades with its "t" (difference / its uncertainty), in
A = 2017-2024 and B = 2025-today.
Second table: the same comparison by ENTRY TIME (New York): 10:30-10:45, 10:45-11:00, 11:00-12:00,
12:00-13:00, 13:00-14:00 (the robot takes no new trades after 14:00).
Rules fixed before looking (docs/RESEARCH_LOG.md, 2026-12-04): with ~15 buckets, about one will show
|t| > 2 by pure chance. A bucket is a SKIP CANDIDATE only if it is worse than the rest in BOTH periods,
with t <= -2 in A (the long run), and there is a plausible market reason; a candidate then gets its own
skip test (portfolio, costs, prop check) before the robot changes.
"""
import sys

import numpy as np
import pandas as pd

from . import orb_narrative as N

ROBOT = {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "entry_until": "14:00"}
NEW_YORK = "America/New_York"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def trades(bars: pd.DataFrame) -> pd.DataFrame:
    from . import strategies
    out = strategies.get("OpeningRangeBreakout")(**ROBOT).run(bars)
    rows = [{"time": t.entry_date, "side": t.side, "gross_bp": t.side * (t.exit_price / t.entry_price - 1) * 1e4}
            for t in (out.trades or []) if t.exit_price is not None]
    T = pd.DataFrame(rows, columns=["time", "side", "gross_bp"])
    T["day"] = pd.DatetimeIndex(pd.DatetimeIndex(T["time"]).tz_convert(NEW_YORK).date) if len(T) else []
    return T


def calendar_facts(first="2015-06-01", last=None) -> pd.DataFrame:
    """One row per NYSE trading day with the calendar labels."""
    import pandas_market_calendars as pmc
    last = last or (pd.Timestamp.today() + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    sched = pmc.get_calendar("XNYS").schedule(first, last)
    days = pd.DatetimeIndex(sched.index).normalize()
    open_set = set(days)
    bdays = pd.bdate_range(first, last)
    closed = {d for d in bdays if d not in open_set}               # weekday exchange holidays
    close_min = sched["market_close"].dt.tz_convert(NEW_YORK)
    f = pd.DataFrame(index=days)
    f["weekday"] = days.day_name()
    f["day before holiday"] = [(d + pd.offsets.BDay(1)) in closed for d in days]
    f["day after holiday"] = [(d - pd.offsets.BDay(1)) in closed for d in days]
    f["early close"] = (close_min.dt.hour * 60 + close_min.dt.minute).to_numpy() < 16 * 60
    md = days.month * 100 + days.day
    f["Christmas - New Year"] = (md >= 1224) | (md <= 102)
    third_fri = (days.day_of_week == 4) & (days.day >= 15) & (days.day <= 21)
    f["options expiry (3rd Fri)"] = third_fri
    f["quarterly expiry"] = third_fri & days.month.isin([3, 6, 9, 12])
    ym = days.year * 100 + days.month
    f["first day of month"] = pd.Series(ym, index=days).ne(pd.Series(ym, index=days).shift(1)).to_numpy()
    f["last day of month"] = pd.Series(ym, index=days).ne(pd.Series(ym, index=days).shift(-1)).to_numpy()
    f["summer (Jul-Aug)"] = days.month.isin([7, 8])
    f["December"] = days.month == 12
    return f


def label(T: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    T = T.join(facts, on="day")
    T["period"] = np.where(T["day"] >= N.B_START, "B", np.where(T["day"] >= N.A_START, "A", "-"))
    return T[(T["period"] != "-") & T["weekday"].notna()]


ENTRY_SLICES = [("10:30-10:45", 630, 645), ("10:45-11:00", 645, 660), ("11:00-12:00", 660, 720),
                ("12:00-13:00", 720, 780), ("13:00-14:00", 780, 840)]


def entry_buckets(T: pd.DataFrame) -> dict:
    ny = pd.DatetimeIndex(T["time"]).tz_convert(NEW_YORK)
    m = pd.Series(ny.hour * 60 + ny.minute, index=T.index)
    return {name: (m >= a) & (m < b) for name, a, b in ENTRY_SLICES}


def buckets(T: pd.DataFrame) -> dict:
    out = {d: T["weekday"] == d for d in WEEKDAYS}
    for c in ("day before holiday", "day after holiday", "early close", "Christmas - New Year",
              "options expiry (3rd Fri)", "quarterly expiry", "first day of month", "last day of month",
              "summer (Jul-Aug)", "December"):
        out[c] = T[c].astype(bool)
    return out


def table(T: pd.DataFrame, split=None) -> pd.DataFrame:
    rows = []
    for name, m in (split or buckets)(T).items():
        row = {"bucket": name}
        for per in ("A", "B"):
            g, rest = T[m & (T.period == per)].gross_bp, T[~m & (T.period == per)].gross_bp
            n = len(g)
            row[f"{per} trades"] = n
            row[f"{per} edge bp"] = g.mean() if n else np.nan
            row[f"{per} vs rest"] = g.mean() - rest.mean() if n else np.nan
            se = np.sqrt(g.var() / n + rest.var() / len(rest)) if n > 1 and len(rest) > 1 else np.nan
            row[f"{per} t"] = row[f"{per} vs rest"] / se if se and se == se else np.nan
        row["candidate"] = bool(row["A vs rest"] < 0 and row["B vs rest"] < 0 and row["A t"] <= -2)
        rows.append(row)
    all_row = {"bucket": "ALL TRADES"}
    for per in ("A", "B"):
        g = T[T.period == per].gross_bp
        all_row.update({f"{per} trades": len(g), f"{per} edge bp": g.mean(), f"{per} vs rest": np.nan,
                        f"{per} t": np.nan})
    all_row["candidate"] = False
    return pd.DataFrame(rows + [all_row]).set_index("bucket")


def show(t: pd.DataFrame) -> str:
    f = t.copy().astype(object)
    for c in t.columns:
        if c.endswith("trades"):
            f[c] = [f"{v:,.0f}" for v in t[c]]
        elif c.endswith(" t"):
            f[c] = ["" if v != v else f"{v:+.1f}" for v in t[c]]
        elif c == "candidate":
            f[c] = ["<- CANDIDATE" if v else "" for v in t[c]]
        else:
            f[c] = ["" if v != v else f"{v:+.2f}" for v in t[c]]
    return f.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    from .intraday_edges import load_alpaca
    facts = calendar_facts()
    parts = {}
    for t in [a.upper() for a in args] or N.ETFS:
        try:
            parts[t] = label(trades(load_alpaca(t)), facts)
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        print(f"  {t:5s} {len(parts[t]):5,d} robot trades", flush=True)
    if not parts:
        return
    print("\nRobot's ORB (60m, 1R, skip FOMC, no entries after 14:00). Edge per trade in bp, before costs.\n"
          "'vs rest' = bucket minus all other trades; t = that difference / its uncertainty (|t| > 2 by chance\n"
          "in ~1 of 15 buckets). Candidate = worse in A AND B, with t <= -2 in A. A = 2017-24, B = 2025+.")
    groups = [("ALL MARKETS", list(parts))]
    ours = [t for t in N.PORTFOLIO if t in parts]
    if ours and len(ours) < len(parts):
        groups.append(("OUR 3 MARKETS (EWG, QQQ, GLD)", ours))
    for title, names in groups:
        T = pd.concat([parts[t] for t in names], ignore_index=True)
        print(f"\n{title}: by calendar day\n" + show(table(T)))
        print(f"\n{title}: by entry time (New York)\n" + show(table(T, entry_buckets)))


if __name__ == "__main__":
    main()
