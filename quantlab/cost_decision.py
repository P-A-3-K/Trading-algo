"""Decision table: at what REAL cost per trade is the FTMO challenge still worth buying?

    python -m quantlab.cost_decision                 # the robot's portfolio on the ETF stand-ins, 2016-today

The fill report (python -m quantlab.fills, on the server) measures what the robot's trades really
cost: "cost per round trip" in bp of the position (spread paid in and out + slippage + commission).
This table answers the question that number decides. The robot's portfolio (ORB 60m, skip FOMC,
target 1R; EWG / QQQ / GLD as stand-ins for GER40 / US100 / gold, weights 33.5 / 25.6 / 40.8) is
backtested once, then costed at several round-trip costs, each run through the prop simulation:
the challenge at 2x, and the plan (2x, step down to 1x after -4%, then 1x funded; EUR 599 fee).
Read the row nearest to the fill report's cost per round trip. The row "assumed" is the setting
used so far on the Portfolio page (spread 0.4 bp + slippage 5% of a 5-minute candle).
Results are saved in data/edges/cost_decision.csv. Needs Alpaca keys (5-minute ETF history).
"""
import sys

import numpy as np
import pandas as pd

from . import download as dl
from . import prop, strategies

LEGS = {"EWG": 0.335, "QQQ": 0.256, "GLD": 0.408}
ORB = ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "entry_until": "14:00"})
ROUND_TRIP_BP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
PLAN = prop.Plan("Your plan: 2x (1x after -4%), then 1x", 2.0, 1.0, cushion_size=1.0, cushion_dd=0.04)
SIZE = 2.0


def cost_levels() -> dict:
    from .costs import CostModel
    levels = {"assumed (0.4 bp + 5%)": CostModel(spread_bps=0.4, extended_spread_bps=10.0, slippage_range=0.05,
                                                  impact=0.1, account=10_000, bar_spread=False)}
    for rt in ROUND_TRIP_BP:                       # half the round trip on each fill, nothing else
        levels[f"{rt:g} bp per round trip"] = CostModel(spread_bps=rt / 2, extended_spread_bps=rt / 2, slippage_range=0.0,
                                                        impact=0.0, bar_spread=False, swap_long_bps=0.0,
                                                        swap_short_bps=0.0)
    return levels


def table(loader=None, legs=None, sims: int = 2000, progress=print) -> pd.DataFrame:
    from .backtest import simulate
    loader = loader or (lambda t: dl.load_bars(t, "5m", "all"))
    legs = legs or LEGS
    runs = {}
    for t in legs:
        bars = loader(t)
        out = strategies.get(ORB[0])(**ORB[1]).run(bars)
        runs[t] = (bars, out)
        progress(f"  {t:5s} {len(out.trades or []):,} trades")
    rows = []
    for name, model in cost_levels().items():
        daily = {}
        for t, (bars, out) in runs.items():
            daily[t] = prop.daily_results(simulate(bars, out, costs=model.prepare(bars)).returns)
        days = pd.DatetimeIndex(sorted(set().union(*(d.ret.index for d in daily.values()))))
        first = max(d.ret.index[0] for d in daily.values())
        days = days[days >= first]
        ret = sum(daily[t].ret.reindex(days).fillna(0.0) * w for t, w in legs.items())
        low = sum(daily[t].low.reindex(days).fillna(0.0) * w for t, w in legs.items())
        src = prop.DailyResults(ret, low)
        c = next(r for r in prop.check(src, sizes=[SIZE], sims=sims)["rows"] if r["size"] == SIZE)
        p = prop.plans(src, plan_list=[PLAN], sims=sims)["rows"][0]
        sd = ret.std()
        rows.append({"cost": name, "sharpe": ret.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
                     "return/yr 1x": (1 + ret).prod() ** (252 / len(ret)) - 1,
                     "2x pass": c["pass"], "2x fail": c["fail"], "2x months": c["months"],
                     "plan funded 12 mo": p["funded_12"], "plan funded 24 mo": p["funded_24"],
                     "plan challenges": p["attempts"], "plan net EUR": p["net"],
                     "plan net bad 10%": p["net_p10"]})
        progress(f"  {name}: done")
    return pd.DataFrame(rows).set_index("cost")


def show(t: pd.DataFrame) -> str:
    f = t.copy().astype(object)
    for c in t.columns:
        if c in ("sharpe", "plan challenges"):
            f[c] = [f"{v:.2f}" for v in t[c]]
        elif c == "2x months":
            f[c] = ["" if v is None or v != v else f"{v:.1f}" for v in t[c]]
        elif "EUR" in c or "bad" in c:
            f[c] = [f"{v:,.0f}" for v in t[c]]
        else:
            f[c] = [f"{v * 100:.1f}%" for v in t[c]]
    return f.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    print("Backtesting the robot's portfolio on 5-minute ETF history, then costing it 8 ways (a few minutes)...")
    t = table()
    print("\nThe challenge vs the REAL cost per round trip (from python -m quantlab.fills on the server).")
    print("ORB 60m, skip FOMC, target 1R; EWG/QQQ/GLD 33.5/25.6/40.8; 2016-today; 2,000 simulated futures.\n")
    print(show(t))
    path = dl.DATA_DIR / "edges" / "cost_decision.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path)
    print(f"\n  Saved {path}")
    print("  Read the row nearest to the fill report's 'cost per round trip'. Buy the challenge only where the")
    print("  plan's net is clearly positive and 2x fails well below it passes.")


if __name__ == "__main__":
    main()
