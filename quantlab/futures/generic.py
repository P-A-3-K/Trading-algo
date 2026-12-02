"""FTMO (CFDs) vs a futures prop firm (exchange futures), for the robot's ORB portfolio.

    python -m quantlab.futures.generic                   # both, 2016-today, ETF stand-ins
    python -m quantlab.futures.generic --ftmo-cost 1.4   # FTMO at the fill report's real cost per round trip

Futures prop firms (Topstep-, Apex-style) trade real exchange futures: Nasdaq 100 (MNQ, micro),
gold (MGC, micro), DAX (FDXS, micro, on Eurex: most US futures firms do NOT offer it). Futures are
cheap to trade, but the rules are tighter: a one-step evaluation (+6%) with a TRAILING drawdown
(the loss limit follows the highest end-of-day balance until it reaches the start balance),
a daily loss limit, a monthly fee while evaluating and an activation fee when passing.
This runs the same ORB trades (60m, target 1R, skip FOMC) through:
  * FTMO 2-Step, 100K, the plan (2x, 1x after -4%, then 1x), EUR 540 refunded, 80% split, with the
    costs assumed so far (or --ftmo-cost bp per round trip);
  * futures 50K / 100K / 150K (typical rules and fees, ILLUSTRATIVE: check the firm's current ones),
    90% split, with futures costs from the contract specs below, at several sizes;
and shows how many whole contracts each size needs today: micro contracts are coarse, so small
accounts can't hold the planned size (the "contracts" table).
Two futures portfolios: Nasdaq + gold (CME only, what most futures firms offer) and Nasdaq + gold
+ micro-DAX. Weights: equal risk. Currencies: EUR (FTMO) and USD (futures) are compared 1:1.
"""
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import download as dl
from .. import prop, strategies
from ..portfolio import equal_risk_weights

ORB = ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True})
FTMO_LEGS = {"EWG": 0.335, "QQQ": 0.256, "GLD": 0.408}


@dataclass
class Contract:
    name: str
    etf: str                 # the 5-minute stand-in for the backtest
    level_ticker: str        # Yahoo ticker for today's price level
    level: float             # fallback price level (2026-12-02)
    multiplier: float        # currency per point
    tick: float              # points
    commission: float        # per contract, round trip, all fees (typical prop-firm micro rate)
    slip_ticks: float = 2.5  # spread (1 tick in + out) + stop-entry slippage 1 tick + exits 0.5 on average

    def round_trip_bp(self, level: float) -> float:
        return (self.slip_ticks * self.tick / level + self.commission / (self.multiplier * level)) * 1e4

    def notional(self, level: float) -> float:
        return self.multiplier * level


CONTRACTS = {
    "MNQ": Contract("Micro Nasdaq 100 (CME)", "QQQ", "^NDX", 27369.0, 2.0, 0.25, 1.5),
    "MGC": Contract("Micro gold (CME)", "GLD", "GC=F", 3673.0, 10.0, 0.10, 1.5),
    "FDXS": Contract("Micro DAX (Eurex)", "EWG", "^GDAXI", 25582.0, 1.0, 1.0, 1.5),
}
FUTURES_SETS = {"Nasdaq + gold (CME)": ["MNQ", "MGC"], "Nasdaq + gold + micro-DAX": ["MNQ", "MGC", "FDXS"]}


@dataclass
class FuturesFirm:
    label: str
    account: float
    rules: prop.Rules
    monthly_fee: float
    activation_fee: float
    split: float = 0.9


FIRMS = [   # typical one-step futures evaluations (late 2026); illustrative, firms change these often
    FuturesFirm("Futures 50K", 50_000, prop.Rules(target=0.06, target2=0.0, max_loss=0.04, trailing=True,
                                                  daily_loss=0.02, min_days=2), 100.0, 100.0),
    FuturesFirm("Futures 100K", 100_000, prop.Rules(target=0.06, target2=0.0, max_loss=0.03, trailing=True,
                                                    daily_loss=0.02, min_days=2), 150.0, 100.0),
    FuturesFirm("Futures 150K", 150_000, prop.Rules(target=0.06, target2=0.0, max_loss=0.03, trailing=True,
                                                    daily_loss=0.02, min_days=2), 200.0, 100.0),
]
FUTURES_PLANS = [(c, f) for c in (0.5, 0.75, 1.0, 1.5) for f in (0.5, 0.75)]
FTMO_PLAN = prop.Plan("FTMO plan: 2x (1x after -4%), then 1x", 2.0, 1.0, cushion_size=1.0, cushion_dd=0.04)


def levels(loader=None) -> dict:
    """Today's price level per contract (Yahoo), falling back to the built-in levels."""
    out = {}
    for k, c in CONTRACTS.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bars = (loader or (lambda t: dl.load_bars(t, "1d")))(c.level_ticker)
            out[k] = float(bars["close"].dropna().iloc[-1])
        except Exception:
            out[k] = c.level
    return out


def flat_cost(rt_bp: float):
    from ..costs import CostModel
    return CostModel(spread_bps=rt_bp / 2, extended_spread_bps=rt_bp / 2, slippage_range=0.0, impact=0.0,
                     bar_spread=False, swap_long_bps=0.0, swap_short_bps=0.0)


def assumed_ftmo_cost():
    from ..costs import CostModel
    return CostModel(spread_bps=0.4, extended_spread_bps=10.0, slippage_range=0.05, impact=0.1, account=10_000,
                     bar_spread=False)


def combine(daily: dict, weights: dict) -> prop.DailyResults:
    first = max(d.ret.index[0] for d in daily.values())
    days = pd.DatetimeIndex(sorted(set().union(*(d.ret.index for d in daily.values()))))
    days = days[days >= first]
    ret = sum(daily[k].ret.reindex(days).fillna(0.0) * w for k, w in weights.items())
    low = sum(daily[k].low.reindex(days).fillna(0.0) * w for k, w in weights.items())
    return prop.DailyResults(ret, low)


def run(loader=None, level_loader=None, ftmo_cost: float = None, sims: int = 2000, progress=print) -> dict:
    from ..backtest import simulate
    loader = loader or (lambda t: dl.load_bars(t, "5m", "all"))
    runs = {}
    for etf in sorted({c.etf for c in CONTRACTS.values()} | set(FTMO_LEGS)):
        bars = loader(etf)
        runs[etf] = (bars, strategies.get(ORB[0])(**ORB[1]).run(bars))
        progress(f"  {etf:5s} {len(runs[etf][1].trades or []):,} ORB trades")
    daily_of = lambda etf, model: prop.daily_results(simulate(runs[etf][0], runs[etf][1],
                                                              costs=model.prepare(runs[etf][0])).returns)
    lv = levels(level_loader)
    specs = pd.DataFrame([{"contract": k, "market": c.name, "price level": lv[k],
                           "contract value": c.notional(lv[k]), "tick bp": c.tick / lv[k] * 1e4,
                           "commission bp": c.commission / c.notional(lv[k]) * 1e4,
                           "cost per round trip bp": c.round_trip_bp(lv[k])} for k, c in CONTRACTS.items()]).set_index("contract")
    rows, contracts = [], []
    # FTMO
    fm = flat_cost(ftmo_cost) if ftmo_cost else assumed_ftmo_cost()
    src = combine({e: daily_of(e, fm) for e in FTMO_LEGS}, FTMO_LEGS)
    p = prop.plans(src, rules=prop.PRESETS["ftmo_2step"][1], plan_list=[FTMO_PLAN], sims=sims, fee=540.0,
                   account=100_000.0, split=0.8, refund=True)["rows"][0]
    rows.append({"firm": "FTMO 2-Step 100K", "markets": "GER40 + US100 + gold", "plan": "2x (1x after -4%) -> 1x",
                 "cost": f"{ftmo_cost:g} bp" if ftmo_cost else "assumed (~1.9 bp)", **_plan_cols(p, src)})
    progress("  FTMO: done")
    # Futures
    for set_name, keys in FUTURES_SETS.items():
        daily = {k: daily_of(CONTRACTS[k].etf, flat_cost(specs.loc[k, "cost per round trip bp"])) for k in keys}
        w = equal_risk_weights({k: d.ret for k, d in daily.items()}, total=1.0)
        src = combine(daily, w)
        for firm in FIRMS:
            plan_list = [prop.Plan(f"{c:g}x -> {f:g}x", c, f) for c, f in FUTURES_PLANS]
            res = prop.plans(src, rules=firm.rules, plan_list=plan_list, sims=sims, fee=firm.monthly_fee,
                             account=firm.account, split=firm.split, refund=False, monthly_fee=firm.monthly_fee,
                             activation_fee=firm.activation_fee)["rows"]
            for r in res:
                rows.append({"firm": firm.label, "markets": set_name, "plan": r["label"], "cost": "futures specs",
                             **_plan_cols(r, src)})
            for c in sorted({x for pair in FUTURES_PLANS for x in pair}):
                for k in keys:
                    want = firm.account * w[k] * c / specs.loc[k, "contract value"]
                    contracts.append({"firm": firm.label, "markets": set_name, "size": c, "contract": k,
                                      "contracts wanted": want, "whole contracts": int(round(want))})
        progress(f"  {set_name}: done")
    return {"specs": specs, "table": pd.DataFrame(rows), "contracts": pd.DataFrame(contracts)}


def _plan_cols(r: dict, src: prop.DailyResults) -> dict:
    return {"funded 12 mo": r["funded_12"], "funded 24 mo": r["funded_24"], "evaluations": r["attempts"],
            "fees": r["fees"], "payouts": r["payouts"], "net": r["net"], "net bad 10%": r["net_p10"],
            "funded lost": r["lost_funded"]}


def contract_check(contracts: pd.DataFrame) -> pd.DataFrame:
    """Per firm, portfolio and size: whole contracts per market, and how far that is from the plan."""
    c = contracts.copy()
    c["off by"] = np.where(c["contracts wanted"] > 0, c["whole contracts"] / c["contracts wanted"] - 1, np.nan)
    c["ok"] = (c["whole contracts"] >= 1) & (c["off by"].abs() <= 0.25)
    g = c.groupby(["firm", "markets", "size"])
    return pd.DataFrame({"contracts (wanted -> whole)": g.apply(
        lambda x: ", ".join(f"{k} {a:.1f}->{b}" for k, a, b in zip(x.contract, x["contracts wanted"], x["whole contracts"])),
        include_groups=False), "all within 25%": g["ok"].all()})


def show(res: dict, best: int = 3) -> str:
    out = ["CONTRACTS AND COSTS (today's price levels; typical micro commissions; 2.5 ticks of spread + slippage)",
           res["specs"].round({"price level": 0, "contract value": 0, "tick bp": 3, "commission bp": 2,
                               "cost per round trip bp": 2}).to_string()]
    t = res["table"].copy()
    ftmo = t[t.firm.str.startswith("FTMO")]
    fut = t[~t.firm.str.startswith("FTMO")].sort_values("net", ascending=False)
    top = fut.groupby(["firm", "markets"], sort=False).head(best).sort_values(["markets", "firm", "net"],
                                                                              ascending=[True, True, False])
    show_t = pd.concat([ftmo, top]).set_index(["firm", "markets", "plan"])
    f = show_t.copy().astype(object)
    for c in show_t.columns:
        if c in ("funded 12 mo", "funded 24 mo", "funded lost"):
            f[c] = [f"{v * 100:.0f}%" for v in show_t[c]]
        elif c == "evaluations":
            f[c] = [f"{v:.1f}" for v in show_t[c]]
        elif c != "cost":
            f[c] = [f"{v:,.0f}" for v in show_t[c]]
    out += ["", f"THE JOURNEY OVER 3 YEARS (2,000 simulated futures; futures: best {best} sizes per account, "
                "sizes = challenge -> funded)", f.to_string()]
    out += ["", "WHOLE CONTRACTS NEEDED TODAY (wanted -> rounded); the plan only holds where all are within 25%",
            contract_check(res["contracts"]).to_string()]
    return "\n".join(out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    ftmo_cost = None
    if "--ftmo-cost" in args:
        i = args.index("--ftmo-cost"); ftmo_cost = float(args[i + 1])
    print("Backtesting the robot's ORB on 5-minute ETF history, then FTMO vs futures prop rules (a few minutes)...")
    res = run(ftmo_cost=ftmo_cost)
    print("\n" + show(res))
    path = dl.DATA_DIR / "edges" / "futures_prop.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    res["table"].to_csv(path, index=False)
    print(f"\n  Saved {path}")
    print("  Futures rules, fees and commissions are typical values: check the firm's current rules before buying.")


if __name__ == "__main__":
    main()
