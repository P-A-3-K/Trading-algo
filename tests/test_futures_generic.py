"""Futures prop comparison: contract costs, monthly/activation fees, whole-contract check, end to end."""
import numpy as np
import pandas as pd

from quantlab.futures import generic as F
from quantlab import prop


def market(days=260, seed=4):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2025-01-02", periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0.00002, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": 1.0}, index=idx)


def test_contract_costs():
    mnq = F.CONTRACTS["MNQ"]
    # 2.5 ticks of 0.25 at 25,000 = 0.25 bp; $1.5 on $50,000 = 0.3 bp
    assert abs(mnq.round_trip_bp(25_000) - 0.55) < 1e-9
    assert mnq.notional(25_000) == 50_000


def test_monthly_and_activation_fees():
    rng = np.random.default_rng(0)
    ret = pd.Series(rng.normal(0.002, 0.004, 600), index=pd.bdate_range("2020-01-01", periods=600))
    src = prop.DailyResults(ret, ret.clip(upper=0))
    rules = prop.Rules(target=0.06, target2=0.0, max_loss=0.04, trailing=True, daily_loss=0.02)
    plain = prop.plans(src, rules=rules, plan_list=[prop.Plan("1x", 1.0, 1.0)], sims=200, fee=100.0, refund=False)
    paid = prop.plans(src, rules=rules, plan_list=[prop.Plan("1x", 1.0, 1.0)], sims=200, fee=100.0, refund=False,
                      monthly_fee=100.0, activation_fee=150.0)
    assert paid["rows"][0]["fees"] > plain["rows"][0]["fees"] + 150 * plain["rows"][0]["funded_ever"] - 1
    assert paid["rows"][0]["funded_12"] == plain["rows"][0]["funded_12"]          # fees don't change trading


def test_end_to_end_and_contract_check():
    res = F.run(loader=lambda t: market(seed=len(t) + ord(t[0])), level_loader=lambda t: (_ for _ in ()).throw(OSError()),
                sims=100, progress=lambda *a: None)
    t = res["table"]
    assert (t.firm == "FTMO 2-Step 100K").sum() == 1
    assert len(t) == 1 + len(F.FUTURES_SETS) * len(F.FIRMS) * len(F.FUTURES_PLANS)
    assert res["specs"].loc["MNQ", "price level"] == F.CONTRACTS["MNQ"].level             # fallback levels
    chk = F.contract_check(res["contracts"])
    # a 50K account at 0.5x can't hold the Nasdaq leg in micro contracts (well under one contract)
    row = chk.loc[("Futures 50K", "Nasdaq + gold (CME)", 0.5)]
    assert not row["all within 25%"]
    out = F.show(res)
    assert "WHOLE CONTRACTS" in out and "FTMO 2-Step 100K" in out
