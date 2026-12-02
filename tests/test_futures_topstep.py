"""Topstep rules: Combine pass / trailing MLL / consistency, XFA payouts, loss limit at $0, DLL."""
import numpy as np
import pandas as pd

from quantlab.futures import topstep as T
from quantlab.futures.contracts import TOPSTEP

ACC = T.ACCOUNTS[0]            # 50K: target $3,000, MLL $2,000, DLL $1,000, caps $2k / $3k


def play(daily_dollars, lows=None, **kw):
    r = np.asarray(daily_dollars, float)[None, :] / ACC.size
    lo = (np.minimum(r, 0) if lows is None else np.asarray(lows, float)[None, :] / ACC.size)
    return T.journey(r, lo, ACC, 1.0, 1.0, **kw)


def test_contract_costs():
    mnq = TOPSTEP["MNQ"]
    # 2.5 ticks x 0.25 / 25,000 = 0.25 bp; $1.22 / $50,000 = 0.244 bp
    assert abs(mnq.round_trip_bp(25_000) - 0.494) < 1e-9


def test_combine_pass_and_consistency_raises_target():
    r = play([600] * 5 + [0] * 30, dll=False)                 # +$3,000 in 5 days, best day 20% of target
    assert r["funded 6 mo"] == 1.0 and r["combines"] == 1
    r = play([2_400, 0, 0], dll=False)                         # best day $2,400 > 55% of $3,000: not passed yet
    assert r["funded 6 mo"] == 0.0
    r = play([2_400] + [500] * 4 + [0] * 20, dll=False)        # target rises to 2,400 / 0.55 = $4,364 -> day 5
    assert r["funded 6 mo"] == 1.0


def test_trailing_mll_breaks_the_combine():
    # up $1,500 (MLL trails to -$500), then down $2,100 (to -$600) -> below the trailing limit -> Reset
    r = play([1_500, -2_100] + [0] * 5, dll=False)
    assert r["combines"] == 2 and r["fees $"] == 2 * ACC.monthly
    r = play([-1_900] + [0] * 5, dll=False)                     # -$1,900 from the start: still alive
    assert r["combines"] == 1


def test_xfa_standard_payout_and_zero_floor():
    days = [600] * 5 + [500] * 5 + [0] * 3 + [-1_100] + [0] * 10
    r = play(days, dll=False)
    # Combine passed on day 5; XFA: 5 x $500 = $2,500 -> payout 50% = $1,250, 90% = $1,125;
    # the loss limit is then $0 with $1,250 left; a -$1,100 day leaves $150 -> alive
    assert r["payouts"] == 1 and abs(r["paid $"] - 1_125) < 1e-6 and r["XFAs lost"] == 0
    r = play(days[:13] + [-1_300] + [0] * 10, dll=False)        # -$1,300 > $1,250 left -> XFA lost
    assert r["XFAs lost"] == 1 and r["combines"] == 2


def test_daily_loss_limit_stops_the_day_and_doubles_caps():
    r = play([-1_500] + [0] * 5, lows=[-1_500] + [0] * 5, dll=True)   # flattened at -$1,000: no failure
    assert r["combines"] == 1
    days = [600] * 5 + [2_000] * 5 + [0] * 3
    no = play(days, dll=False)                                  # cap $2,000 -> paid $1,800
    yes = play(days, dll=True)                                  # cap doubled: 50% of $10,000 = $5,000 > $4,000 cap
    assert abs(no["paid $"] - 1_800) < 1e-6 and abs(yes["paid $"] - 3_600) < 1e-6


def test_consistency_path():
    days = [600] * 5 + [500, 500, 500] + [0] * 3
    r = play(days, path="consistency", dll=False)               # 3 days, best 33% of $1,500 -> payout $750
    assert r["payouts"] == 1 and abs(r["paid $"] - 0.9 * 750) < 1e-6
    r = play([600] * 5 + [1_000, 200, 200] + [0] * 3, path="consistency", dll=False)   # best 71%: not yet
    assert r["payouts"] == 0


def test_run_and_contracts_table():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2017-01-02", periods=900)
    ret = pd.Series(rng.normal(0.0003, 0.004, 900), index=idx)
    from quantlab import prop
    src = prop.DailyResults(ret, ret.clip(upper=0) * 1.3)
    t = T.run(src, sims=100, combine_sizes=(1.0,), xfa_sizes=(0.5,))
    assert len(t) == len(T.ACCOUNTS) * len(T.PATHS) and "net $" in T.show(t)
    specs = pd.DataFrame({"contract value $": [54_738.0, 36_730.0]}, index=["MNQ", "MGC"])
    c = T.contracts_needed({"MNQ": 0.4, "MGC": 0.6}, specs)
    assert c.loc[("50K", 0.5), "holds the plan"] == "no"            # 0.2 MNQ -> 0 contracts
