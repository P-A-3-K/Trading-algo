"""Funded at 1x, then 2x once a profit buffer is banked? vs the plain plans.

    python -m quantlab.plan_buffer            # the robot's portfolio (ETF stand-ins, 2016-today)

Plans (FTMO 2-Step 100K, EUR 540 refunded with the first payout, 80% split, monthly payouts):
  * 3x -> 1x                       challenge at 3x, funded at 1x, every month's profit paid out
  * 3x -> 2x                       funded at 2x straight away
  * 3x -> 1x, 2x after +5% kept    funded at 1x and NO payouts until the account is +5%; from then on
                                   2x while the account holds that buffer (back to 1x below it), and
                                   each month only the profit ABOVE the buffer is paid out
  * 3x -> 1x, 2x after +10% kept   the same with a 10% buffer
  * 2x (1x after -4%) -> 1x        the original plan, for reference
The buffer is unpaid profit: it widens the distance to FTMO's 10% max-loss line (to 15% / 20%),
but it is lost with the account. "unpaid at end" = profit still in the funded account after the
3 years (mostly the kept buffer; yours if withdrawn later, after the 80% split); "net + unpaid"
adds it so buffer plans aren't penalised for the simulation stopping. At 1 bp and 1.5 bp per round trip (the measured cost so far and
a stress test). Same simulation as the Portfolio page (2,000 futures, 36 months, 10-day blocks).
"""
import sys

import pandas as pd

from . import cost_decision as CD
from . import download as dl
from . import prop, strategies

PLANS = [
    prop.Plan("3x -> 1x", 3.0, 1.0),
    prop.Plan("3x -> 2x", 3.0, 2.0),
    prop.Plan("3x -> 1x, 2x after +5% kept", 3.0, 1.0, boost_size=2.0, boost_buffer=0.05),
    prop.Plan("3x -> 1x, 2x after +10% kept", 3.0, 1.0, boost_size=2.0, boost_buffer=0.10),
    prop.Plan("2x (1x after -4%) -> 1x", 2.0, 1.0, cushion_size=1.0, cushion_dd=0.04),
]
COSTS = ("1 bp per round trip", "1.5 bp per round trip")


def sources(loader=None, progress=print) -> dict:
    """{cost name: DailyResults of the robot's portfolio}."""
    from .backtest import simulate
    loader = loader or (lambda t: dl.load_bars(t, "5m", "all"))
    runs = {}
    for t in CD.LEGS:
        bars = loader(t)
        runs[t] = (bars, strategies.get(CD.ORB[0])(**CD.ORB[1]).run(bars))
        progress(f"  {t:5s} {len(runs[t][1].trades or []):,} trades")
    levels = CD.cost_levels()
    out = {}
    for name in COSTS:
        daily = {t: prop.daily_results(simulate(b, o, costs=levels[name].prepare(b)).returns) for t, (b, o) in runs.items()}
        first = max(d.ret.index[0] for d in daily.values())
        days = pd.DatetimeIndex(sorted(set().union(*(d.ret.index for d in daily.values()))))
        days = days[days >= first]
        ret = sum(daily[t].ret.reindex(days).fillna(0.0) * w for t, w in CD.LEGS.items())
        low = sum(daily[t].low.reindex(days).fillna(0.0) * w for t, w in CD.LEGS.items())
        out[name] = prop.DailyResults(ret, low)
    return out


def table(srcs: dict, sims: int = 2000) -> pd.DataFrame:
    rows = []
    for name, src in srcs.items():
        res = prop.plans(src, rules=prop.PRESETS["ftmo_2step"][1], plan_list=PLANS, sims=sims)
        for r in res["rows"]:
            rows.append({"cost": name.replace(" per round trip", ""), "plan": r["label"],
                         "funded 12 mo": r["funded_12"], "funded 24 mo": r["funded_24"],
                         "challenges": r["attempts"], "payouts EUR": r["payouts"], "net EUR": r["net"],
                         "net bad 10%": r["net_p10"], "net good 10%": r["net_p90"], "funded lost": r["lost_funded"],
                         "unpaid at end": r["unpaid_end"], "net + unpaid": r["net_with_unpaid"]})
    return pd.DataFrame(rows).set_index(["cost", "plan"])


def show(t: pd.DataFrame) -> str:
    f = t.copy().astype(object)
    for c in t.columns:
        if c.startswith("funded"):
            f[c] = [f"{v * 100:.0f}%" for v in t[c]]
        elif c == "challenges":
            f[c] = [f"{v:.1f}" for v in t[c]]
        else:
            f[c] = [f"{v:,.0f}" for v in t[c]]
    return f.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    print("Backtesting the robot's portfolio (ETF stand-ins, 2016-today), then the plans (a few minutes)...")
    t = table(sources())
    print("\nFTMO 2-Step 100K over 3 years, 2,000 simulated futures. 'kept' = profit buffer never paid out.\n")
    print(show(t))
    path = dl.DATA_DIR / "edges" / "plan_buffer.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path)
    print(f"\n  Saved {path}")


if __name__ == "__main__":
    main()
