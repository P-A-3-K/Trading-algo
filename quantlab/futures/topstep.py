"""Topstep, simulated with its official rules (help.topstep.com, read 2026-12-02), for the robot's ORB.

    python -m quantlab.futures.topstep            # 50K / 100K / 150K, Standard and Consistency payouts
    python -m quantlab.futures.topstep --no-dll   # without the optional Daily Loss Limit

The journey, played on 2,000 simulated 3-year futures (10-day blocks of the real 2016-today results):
  1. TRADING COMBINE (subscription $49 / $99 / $199 a month on the Standard path): reach +6%
     ($3,000 / $6,000 / $9,000) without touching the Maximum Loss Limit ($2,000 / $3,000 / $4,500
     below; it trails the END-OF-DAY high, is hit by any intraday low incl. open trades, and locks at
     the starting balance). Consistency: the best day must stay below 55% of the target (otherwise
     the target rises to best day / 0.55). At least 2 trading days. Broken -> Reset (price = monthly).
  2. Pass -> $149 activation -> EXPRESS FUNDED ACCOUNT (XFA): balance starts at $0, loss limit at
     -$2,000 / -$3,000 / -$4,500, trailing end-of-day, locked at $0 once reached; after the FIRST
     payout it is $0 for good (you can only lose what is left after payouts). Payouts: 50% of the
     balance per request, capped, 90% to you:
       Standard path:    5 winning days of $150+ since the last payout;  cap $2k / $3k / $5k
       Consistency path: 3 trading days, best day <= 40% of the profit;  cap $3k / $4k / $6k
     With the optional Daily Loss Limit ($1k / $2k / $3k: the day stops there, no failure) added at
     purchase, the caps double (Topstep's limited-time offer, June 2026 -).
     XFA lost -> a new Trading Combine (Back2Funded reactivation is not modelled).
  3. Live Funded Account call-ups are not modelled (the XFA journey is the conservative case).
Costs: MNQ / MGC futures at today's price levels with Topstep's fees (see contracts.py).
Markets: Nasdaq (MNQ) + gold (MGC), equal risk; Topstep has no DAX. Sizes: 1x = the robot's
position on the whole account size (the portfolio's weights add up to 100%).
NOT ALLOWED AT TOPSTEP: running the robot on a VPS / remote server ("All trading activity must
originate from your personal device"); automation must go through the TopstepX API ($14.50/month).
"""
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import download as dl
from .. import prop, strategies
from ..portfolio import equal_risk_weights
from .contracts import TOPSTEP, flat_cost, price_levels

ORB = ("OpeningRangeBreakout", {"range_minutes": 60, "rr": 1.0, "skip_fomc": True})
MONTH = 21                                  # trading days per month
MONTHS = 36
WIN_DAY = 150.0                             # $ for a "winning day" (Standard path)


@dataclass
class Account:
    label: str
    size: float
    target: float           # $
    mll: float              # $
    dll: float              # $ (optional daily loss limit)
    monthly: float          # Trading Combine, Standard path, $ per month (also the Reset price)
    activation: float       # $ per XFA (Standard path)
    cap_standard: float     # $ per payout request, without DLL
    cap_consistency: float


ACCOUNTS = [
    Account("50K", 50_000, 3_000, 2_000, 1_000, 49.0, 149.0, 2_000, 3_000),
    Account("100K", 100_000, 6_000, 3_000, 2_000, 99.0, 149.0, 3_000, 4_000),
    Account("150K", 150_000, 9_000, 4_500, 3_000, 199.0, 149.0, 5_000, 6_000),
]
COMBINE_SIZES = (0.5, 0.75, 1.0, 1.5, 2.0)
XFA_SIZES = (0.5, 0.75, 1.0)
PATHS = ("standard", "consistency")


def journey(ret: np.ndarray, low: np.ndarray, acc: Account, combine_size: float, xfa_size: float,
            path: str = "standard", dll: bool = True) -> dict:
    """Play Topstep's rules on (sims x days) arrays of daily result / daily low at 1x (fractions of
    the account size). Fixed contracts: results add up in dollars (no compounding)."""
    sims, days = ret.shape
    A = acc.size
    m, tgt = acc.mll / A, acc.target / A
    dll_f = acc.dll / A if dll else np.inf
    cap = (acc.cap_standard if path == "standard" else acc.cap_consistency) * (2 if dll else 1) / A
    stage = np.zeros(sims, dtype=int)                    # 0 = Trading Combine, 1 = XFA
    eq, peak, floor = np.zeros(sims), np.zeros(sims), np.full(sims, -m)   # vs the stage's start
    best = np.zeros(sims)
    n = np.zeros(sims, dtype=int)                        # trading days in the stage
    fees = np.full(sims, acc.monthly)
    combines = np.ones(sims)
    paid = np.zeros(sims)
    paid_once = np.zeros(sims, dtype=bool)
    wins = np.zeros(sims, dtype=int)
    since_days = np.zeros(sims, dtype=int)
    since_profit, since_best = np.zeros(sims), np.zeros(sims)
    funded_at = np.full(sims, -1)
    lost = np.zeros(sims)
    payouts = np.zeros(sims)
    for t in range(days):
        c = stage == 0
        size = np.where(c, combine_size, xfa_size)
        lo = size * low[:, t]
        pnl = size * ret[:, t]
        stopped = lo <= -dll_f                           # Daily Loss Limit: flattened there, not a failure
        pnl = np.where(stopped, -dll_f, pnl)
        lowest = eq + np.maximum(lo, -dll_f)
        broke = lowest <= floor + 1e-12
        eq = eq + pnl
        n += 1
        peak = np.maximum(peak, eq)
        floor = np.where(c, np.minimum(peak - m, 0.0),
                         np.where(paid_once, 0.0, np.minimum(peak - m, 0.0)))
        best = np.maximum(best, pnl)
        # --- Trading Combine
        fees += np.where(c & (n % MONTH == 0), acc.monthly, 0.0)
        need = np.maximum(tgt, best / 0.55)
        passed = c & ~broke & (eq >= need - 1e-12) & (n >= 2)
        failed_c = c & broke
        # --- Express Funded Account
        x = stage == 1
        wins += x & (pnl * A >= WIN_DAY)
        since_days += x
        since_profit += np.where(x, pnl, 0.0)
        since_best = np.where(x, np.maximum(since_best, pnl), since_best)
        if path == "standard":
            ok = (wins >= 5) & (~paid_once | (since_profit > 0))
        else:
            ok = (since_days >= 3) & (since_profit > 0) & (since_best <= 0.4 * since_profit + 1e-12)
        pay = x & ~broke & ok & (eq > 0)
        req = np.where(pay, np.minimum(0.5 * eq, cap), 0.0)
        paid += 0.9 * req * A
        payouts += pay
        eq = eq - req
        paid_once |= pay
        floor = np.where(pay, 0.0, floor)
        peak = np.where(pay, eq, peak)
        wins = np.where(pay, 0, wins)
        since_days = np.where(pay, 0, since_days)
        since_profit = np.where(pay, 0.0, since_profit)
        since_best = np.where(pay, 0.0, since_best)
        lost_x = x & broke
        lost += lost_x
        # --- Stage changes
        restart = failed_c | lost_x                      # a Reset, or a new Trading Combine
        fees += np.where(restart, acc.monthly, 0.0)
        combines += restart
        fees += np.where(passed, acc.activation, 0.0)
        funded_at = np.where(passed & (funded_at < 0), t, funded_at)
        stage = np.where(passed, 1, np.where(restart, 0, stage))
        reset = passed | restart
        eq = np.where(reset, 0.0, eq)
        peak = np.where(reset, 0.0, peak)
        floor = np.where(reset, -m, floor)
        best = np.where(reset, 0.0, best)
        n = np.where(reset, 0, n)
        paid_once = np.where(reset, False, paid_once)
        wins = np.where(reset, 0, wins)
        since_days = np.where(reset, 0, since_days)
        since_profit = np.where(reset, 0.0, since_profit)
        since_best = np.where(reset, 0.0, since_best)
    got = funded_at >= 0
    within = lambda mo: float((got & (funded_at < mo * MONTH)).mean())
    net = paid - fees
    return {"account": acc.label, "combine x": combine_size, "XFA x": xfa_size, "payout path": path,
            "funded 6 mo": within(6), "funded 12 mo": within(12), "funded 24 mo": within(24),
            "combines": float(combines.mean()), "XFAs lost": float(lost.mean()), "payouts": float(payouts.mean()),
            "fees $": float(fees.mean()), "paid $": float(paid.mean()), "net $": float(net.mean()),
            "net bad 10% $": float(np.percentile(net, 10)), "net good 10% $": float(np.percentile(net, 90))}


def portfolio(loader=None, level_loader=None, progress=print):
    """Daily results at 1x of Nasdaq + gold (equal risk), costed as futures. -> (DailyResults, weights, specs)"""
    from ..backtest import simulate
    loader = loader or (lambda t: dl.load_bars(t, "5m", "all"))
    lv = price_levels(TOPSTEP, level_loader)
    daily, specs = {}, []
    for k, c in TOPSTEP.items():
        bars = loader(c.etf)
        out = strategies.get(ORB[0])(**ORB[1]).run(bars)
        rt = c.round_trip_bp(lv[k])
        daily[k] = prop.daily_results(simulate(bars, out, costs=flat_cost(rt).prepare(bars)).returns)
        specs.append({"contract": k, "market": c.name, "price level": lv[k], "contract value $": c.notional(lv[k]),
                      "fees $ (round trip)": c.commission, "cost per round trip bp": rt})
        progress(f"  {k} ({c.etf} stand-in): {len(out.trades or []):,} ORB trades, {rt:.2f} bp per round trip")
    w = equal_risk_weights({k: d.ret for k, d in daily.items()}, total=1.0)
    first = max(d.ret.index[0] for d in daily.values())
    days = pd.DatetimeIndex(sorted(set().union(*(d.ret.index for d in daily.values()))))
    days = days[days >= first]
    ret = sum(daily[k].ret.reindex(days).fillna(0.0) * w[k] for k in daily)
    low = sum(daily[k].low.reindex(days).fillna(0.0) * w[k] for k in daily)
    return prop.DailyResults(ret, low), w, pd.DataFrame(specs).set_index("contract")


def run(src: prop.DailyResults, dll: bool = True, sims: int = 2000, seed: int = 1, accounts=None,
        combine_sizes=COMBINE_SIZES, xfa_sizes=XFA_SIZES, paths=PATHS) -> pd.DataFrame:
    r1, l1 = prop.parts_of(src)(1.0)
    rng = np.random.default_rng(seed)
    pick = prop.bootstrap_days(len(r1), sims, MONTHS * MONTH, 10, rng)
    R, L = r1[pick], l1[pick]
    rows = [journey(R, L, acc, c, x, p, dll) for acc in (accounts or ACCOUNTS)
            for c in combine_sizes for x in xfa_sizes for p in paths]
    return pd.DataFrame(rows)


def contracts_needed(weights: dict, specs: pd.DataFrame, accounts=None, sizes=None) -> pd.DataFrame:
    rows = []
    for acc in accounts or ACCOUNTS:
        for s in sorted(set(sizes or (COMBINE_SIZES + XFA_SIZES))):
            parts, ok = [], True
            for k, w in weights.items():
                want = acc.size * w * s / specs.loc[k, "contract value $"]
                whole = int(round(want))
                ok &= whole >= 1 and abs(whole / want - 1) <= 0.25
                parts.append(f"{k} {want:.1f}->{whole}")
            rows.append({"account": acc.label, "size": s, "contracts (wanted -> whole)": ", ".join(parts),
                         "holds the plan": "yes" if ok else "no"})
    return pd.DataFrame(rows).set_index(["account", "size"])


def show(table: pd.DataFrame, best: int = 4) -> str:
    t = table.sort_values("net $", ascending=False).groupby(["account", "payout path"], sort=False).head(best)
    t = t.sort_values(["account", "payout path", "net $"], ascending=[True, True, False])
    t = t.set_index(["account", "payout path", "combine x", "XFA x"])
    f = t.copy().astype(object)
    for c in t.columns:
        if c.startswith("funded"):
            f[c] = [f"{v * 100:.0f}%" for v in t[c]]
        elif c in ("combines", "XFAs lost", "payouts"):
            f[c] = [f"{v:.1f}" for v in t[c]]
        else:
            f[c] = [f"{v:,.0f}" for v in t[c]]
    return f.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    dll = "--no-dll" not in args
    print("Backtesting the robot's ORB on Nasdaq + gold (5-minute ETF history), then Topstep's rules...")
    src, w, specs = portfolio()
    print(f"  weights (equal risk): " + ", ".join(f"{k} {v:.0%}" for k, v in w.items()))
    table = run(src, dll=dll)
    print("\nCONTRACTS AND COSTS (today's price levels, Topstep's fees, 2.5 ticks of spread + slippage)")
    print(specs.round({"price level": 0, "contract value $": 0, "cost per round trip bp": 2}).to_string())
    print(f"\nTOPSTEP OVER 3 YEARS ({'with' if dll else 'without'} the Daily Loss Limit; best 4 sizes per account and "
          "payout path; sizes: Trading Combine x -> XFA x)")
    print(show(table))
    print("\nWHOLE CONTRACTS NEEDED TODAY (a size only 'holds the plan' if every market is within 25%)")
    print(contracts_needed(w, specs).to_string())
    path = dl.DATA_DIR / "edges" / "topstep.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"\n  Saved {path}")
    print("  Reminder: Topstep does not allow automated trading from a VPS / remote server (personal device only).")


if __name__ == "__main__":
    main()
