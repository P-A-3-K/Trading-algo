"""Funded buffer plan: no payouts below the buffer, 2x only while the buffer is held."""
import numpy as np
import pandas as pd

from quantlab import plan_buffer as B
from quantlab import prop


def run(plan, daily):
    r = np.asarray(daily, float)[None, :]
    rules = prop.Rules(target=0.10, target2=0.0, max_loss=0.10, daily_loss=0.05)
    return prop.simulate_plan(r, np.minimum(r, 0), rules, plan, r.shape[1], fee=500.0, account=100_000.0,
                              split=0.8, refund=False)


def test_buffer_holds_back_payouts_and_boosts_size():
    days = [0.01] * 10 + [0.0025] * 42          # passes on day 10 at 1x; then +0.25% a day at 1x
    plain = run(prop.Plan("p", 1.0, 1.0), days)
    buf = run(prop.Plan("b", 1.0, 1.0, boost_size=2.0, boost_buffer=0.05), days)
    assert plain[0][0] == 9 and buf[0][0] == 9                 # funded on the same day
    assert plain[3][0] > 0                                     # plain: first month's profit paid
    assert buf[3][0] > 0 and buf[3][0] < plain[3][0] * 1.5     # buffer: paid only above +5% ...
    # ... month 1 (~+5% at 1x, the last day at 2x) leaves little above the buffer: plain pays ~EUR 4,300
    one = run(prop.Plan("b", 1.0, 1.0, boost_size=2.0, boost_buffer=0.05), days[:31])
    one_plain = run(prop.Plan("p", 1.0, 1.0), days[:31])
    assert one[3][0] < 1_000 and one_plain[3][0] > 4_000


def test_buffer_protects_against_a_drop():
    # funded, builds +6% at 1x, then a -12% stretch: plain 2x would be lost, buffer plan survives at 1x
    days = [0.01] * 10 + [0.002] * 30 + [-0.012] * 10 + [0.0] * 5
    direct = run(prop.Plan("d", 1.0, 2.0), days)
    buf = run(prop.Plan("b", 1.0, 1.0, boost_size=2.0, boost_buffer=0.05), days)
    assert direct[4][0] and not buf[4][0]


def test_table_shape():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2016-01-04", periods=800)
    ret = pd.Series(rng.normal(0.0003, 0.003, 800), index=idx)
    src = prop.DailyResults(ret, ret.clip(upper=0))
    t = B.table({"1 bp per round trip": src}, sims=100)
    assert len(t) == len(B.PLANS) and "kept" in B.show(t)


def test_plans_keep_the_buffer_settings():
    """The bug of 2026-12-03: prop.plans() rebuilt each Plan and dropped boost_size / boost_buffer."""
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2016-01-04", periods=1500)
    ret = pd.Series(rng.normal(0.0006, 0.003, 1500), index=idx)
    src = prop.DailyResults(ret, ret.clip(upper=0))
    rows = prop.plans(src, plan_list=B.PLANS[:3], sims=200)["rows"]
    plain, direct, buf = (r["payouts"] for r in rows)
    assert plain < buf < direct
