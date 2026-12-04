"""Weights check: with each market's REAL cost per round trip, which mix of GER40 / US100 / gold?

    python -m quantlab.weights_check                                   # costs measured so far (see below)
    python -m quantlab.weights_check --cost GER40=0.5 US100=1.3 XAUUSD=0.9   # newer numbers (bp per round trip)

The robot's trades (ORB 60m, target 1R, skip FOMC, no entries after 14:00) on the ETF stand-ins
(EWG = GER40, QQQ = US100, GLD = gold; 2016-today), each market charged ITS OWN cost per round trip
(the live fill numbers from the robot dashboard). Weight sets compared (GER40 / US100 / gold, % of the account):
  * current            33.5 / 25.6 / 40.8
  * equal risk         recomputed from 2016-2024 with these costs (the method behind the current weights)
  * less US100         US100 cut to 15%, the rest in the current proportion
  * 50 / 20 / 30       the user's earlier idea
Shown: Sharpe and return per year at 1x (A = 2017-2024 | B = 2025-today), worst drawdown, and the
challenge plan 3x -> 1x (FTMO 2-Step 100K, 2,000 simulated futures): funded within 12 months, net, bad 10%.
Rule (docs/RESEARCH_LOG.md, 2026-12-04): change weights only if a set is clearly better in BOTH periods
AND each market has ~20+ live trades (with 2-3 trades a market's cost is still mostly luck).
"""
import sys

import numpy as np
import pandas as pd

from . import download as dl
from . import prop, strategies

ORB = ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True, "entry_until": "14:00"})
MARKETS = {"GER40": "EWG", "US100": "QQQ", "XAUUSD": "GLD"}
LIVE_COSTS = {"GER40": 0.44, "US100": 1.11, "XAUUSD": 0.81}        # robot dashboard, 2026-12-04 (8 trades)
CURRENT = {"GER40": 0.335, "US100": 0.256, "XAUUSD": 0.408}
A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
PLAN = prop.Plan("3x -> 1x", 3.0, 1.0)


def flat_cost(rt_bp: float):
    """Charges exactly rt_bp per round trip (half on each fill), nothing else."""
    from .costs import CostModel
    return CostModel(spread_bps=rt_bp / 2, extended_spread_bps=rt_bp / 2, slippage_range=0.0, impact=0.0,
                     bar_spread=False, swap_long_bps=0.0, swap_short_bps=0.0)


def daily_legs(costs: dict, loader=None, progress=print) -> dict:
    from .backtest import simulate
    loader = loader or (lambda t: dl.load_bars(t, "5m", "all"))
    legs = {}
    for m, etf in MARKETS.items():
        bars = loader(etf)
        out = strategies.get(ORB[0])(**ORB[1]).run(bars)
        legs[m] = prop.daily_results(simulate(bars, out, costs=flat_cost(costs[m]).prepare(bars)).returns)
        progress(f"  {m:6s} ({etf}): {len(out.trades or []):,} trades, cost {costs[m]:g} bp per round trip")
    return legs


def weight_sets(legs: dict) -> dict:
    a = {m: d.ret[(d.ret.index >= A_START) & (d.ret.index < B_START)] for m, d in legs.items()}
    inv = {m: 1 / r.std() for m, r in a.items()}
    eq = {m: v / sum(inv.values()) * sum(CURRENT.values()) for m, v in inv.items()}
    rest = sum(v for m, v in CURRENT.items() if m != "US100")
    less = {m: (0.15 if m == "US100" else CURRENT[m] / rest * (sum(CURRENT.values()) - 0.15)) for m in CURRENT}
    return {"current": CURRENT, "equal risk (these costs)": eq, "less US100": less,
            "50 / 20 / 30": {"GER40": 0.50, "US100": 0.20, "XAUUSD": 0.30}}


def combine(legs: dict, w: dict) -> prop.DailyResults:
    first = max(d.ret.index[0] for d in legs.values())
    days = pd.DatetimeIndex(sorted(set().union(*(d.ret.index for d in legs.values()))))
    days = days[days >= first]
    ret = sum(legs[m].ret.reindex(days).fillna(0.0) * w[m] for m in legs)
    low = sum(legs[m].low.reindex(days).fillna(0.0) * w[m] for m in legs)
    return prop.DailyResults(ret, low)


def stats(r: pd.Series) -> dict:
    out = {}
    for per, part in (("A", r[(r.index >= A_START) & (r.index < B_START)]), ("B", r[r.index >= B_START])):
        eq = (1 + part).cumprod()
        yrs = len(part) / 252
        out[f"sharpe {per}"] = part.mean() / part.std() * np.sqrt(252) if part.std() > 0 else np.nan
        out[f"return/yr {per}"] = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    eq = (1 + r).cumprod()
    out["worst DD"] = float((eq / eq.cummax() - 1).min())
    return out


def table(legs: dict, sims: int = 2000) -> pd.DataFrame:
    rows = []
    for name, w in weight_sets(legs).items():
        src = combine(legs, w)
        p = prop.plans(src, rules=prop.PRESETS["ftmo_2step"][1], plan_list=[PLAN], sims=sims)["rows"][0]
        rows.append({"weights": name, "GER40 / US100 / gold": " / ".join(f"{w[m] * 100:.1f}" for m in MARKETS),
                     **stats(src.ret), "3x->1x funded 12 mo": p["funded_12"], "net EUR": p["net"],
                     "bad 10%": p["net_p10"]})
    return pd.DataFrame(rows).set_index("weights")


def show(t: pd.DataFrame) -> str:
    f = t.copy().astype(object)
    for c in t.columns:
        if c.startswith("sharpe"):
            f[c] = [f"{v:.2f}" for v in t[c]]
        elif c.startswith(("return", "worst", "3x")):
            f[c] = [f"{v * 100:.1f}%" for v in t[c]]
        elif c in ("net EUR", "bad 10%"):
            f[c] = [f"{v:,.0f}" for v in t[c]]
    return f.to_string()


def parse_costs(args) -> dict:
    costs = dict(LIVE_COSTS)
    if "--cost" in args:
        for a in args[args.index("--cost") + 1:]:
            if "=" not in a:
                break
            k, v = a.split("=", 1)
            k = k.upper().replace(".CASH", "")
            if k in costs:
                costs[k] = float(v)
    return costs


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    costs = parse_costs(args)
    print("Backtesting the robot on the ETF stand-ins with each market's own cost (a few minutes)...")
    t = table(daily_legs(costs))
    print("\nA = 2017-2024, B = 2025-today; return at 1x; plan = 3x challenge -> 1x funded, FTMO 2-Step 100K.\n")
    print(show(t))
    print("\n  Change weights only if a set is clearly better in BOTH periods and each market has ~20+ live trades.")


if __name__ == "__main__":
    main()
