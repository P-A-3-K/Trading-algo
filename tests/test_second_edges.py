import numpy as np
import pandas as pd

from quantlab import edges as E
from quantlab import second_edges as S
from quantlab import strategies
from quantlab.strategy import check_no_lookahead


def daily(n=900, seed=2):
    idx = pd.bdate_range("2021-01-04", periods=n)
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0003, 0.01, n)))
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": 1.0}, index=idx)


def fx_5m(days=40, seed=3):
    """24-hour 5-minute candles (Mon-Fri), London clock, like an FX pair."""
    d = pd.bdate_range("2024-03-04", periods=days)
    idx = pd.DatetimeIndex([t for x in d for t in pd.date_range(f"{x.date()} 00:00", periods=288, freq="5min",
                                                               tz="Europe/London")])
    r = np.random.default_rng(seed)
    c = 1.1 * np.exp(np.cumsum(r.normal(0, 0.0003, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0001, "low": np.minimum(o, c) * 0.9999,
                         "close": c, "volume": 1.0}, index=idx)


def test_turn_of_month_window():
    bars = daily()
    pos = strategies.get("TurnOfMonth")().run(bars).positions
    jan = pos["2021-01-26":"2021-02-08"]
    # Jan 2021: last trading day Fri 29th -> bought at the close of Thu 28th; sold at the close of Wed 3 Feb
    assert jan[jan > 0].index.strftime("%m-%d").tolist() == ["01-28", "01-29", "02-01", "02-02"]
    assert 0.15 < (pos > 0).mean() < 0.25                              # ~4 of ~21 days a month
    assert check_no_lookahead(strategies.get("TurnOfMonth")(), bars) == []


def test_asian_range_breakout_trades_in_london_hours():
    bars = fx_5m()
    ORB = strategies.get("OpeningRangeBreakout")
    t = ORB(session="Asia-London", range_minutes=480, rr=1.0).run(bars).trades
    assert len(t) > 20
    times = [x.entry_date.tz_convert("Europe/London") for x in t]
    assert all(8 * 60 <= x.hour * 60 + x.minute < 16 * 60 + 30 for x in times)
    assert all(x.exit_date.tz_convert("Europe/London").hour * 60 + x.exit_date.tz_convert("Europe/London").minute
               < 16 * 60 + 30 for x in t)
    assert check_no_lookahead(ORB(session="Asia-London", range_minutes=480, rr=1.0), bars) == []


def test_screens_run_end_to_end(monkeypatch):
    monkeypatch.setattr(E, "MIN_BARS", 50)
    m, port, _ = E.run(["EURUSD", "XAUUSD"], loader=lambda s: fx_5m(seed=len(s)), progress=lambda *a: None,
                       strategy_set=S.LONDON, costs={"full": S.london_costs()["no costs"],
                                                     "no costs": S.london_costs()["no costs"]},
                       groups=S.LONDON_GROUPS, unit="candles", a_start=pd.Timestamp("2024-01-01"))
    assert set(m.strategy) == set(S.LONDON) and len(port) == len(S.LONDON)
    m, port, _ = E.run(["SPY"], loader=lambda s: daily(), progress=lambda *a: None, strategy_set=S.MONTH,
                       costs=S.month_long_costs(), groups=S.MONTH_LONG_GROUPS, a_start=pd.Timestamp("2021-06-01"))
    assert list(port.index) == list(S.MONTH) and m["sharpe A"].notna().all()
