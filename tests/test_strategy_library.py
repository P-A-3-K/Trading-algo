import numpy as np
import pandas as pd
import pytest

from quantlab import strategies
from quantlab.data import synthetic_prices
from quantlab.strategy import check_no_lookahead


def session(day, opens, ranges):
    """One regular session of 5m bars from 9:30; each bar: (open, high, low, close)."""
    idx = pd.date_range(f"{day} 09:30", periods=len(opens), freq="5min", tz="America/New_York")
    return pd.DataFrame([{"open": o, "high": h, "low": l, "close": c, "volume": 1.0}
                         for o, h, l, c in zip(opens, *ranges)], index=idx)


def flat_day(day, n=78, px=100.0):
    return session(day, [px] * n, ([px + 0.1] * n, [px - 0.1] * n, [px] * n))


def test_orb_long_breakout_target_and_one_trade_per_day():
    d = flat_day("2024-03-04")
    d.iloc[7:] = [[100.4, 100.45, 100.35, 100.4, 1.0]] * (len(d) - 7)   # after the break: above the stop
    d.iloc[6] = [100.0, 100.3, 99.95, 100.3, 1.0]          # 10:00 bar breaks the 100.1 range high
    d.iloc[8] = [100.4, 100.9, 100.3, 100.8, 1.0]          # reaches the 2R target: 100.1 + 2 x 0.2 = 100.5
    d.iloc[20] = [100.0, 100.8, 99.0, 100.0, 1.0]           # later breaks: ignored (one trade a day)
    t = strategies.get("OpeningRangeBreakout")(rr=2.0).run(d).trades
    assert len(t) == 1
    x = t[0]
    assert x.side == 1 and x.entry_price == pytest.approx(100.1) and x.stop == pytest.approx(99.9)
    assert x.exit_price == pytest.approx(100.5) and x.exit_reason == "target"
    assert x.entry_date.strftime("%H:%M") == "10:00"


def test_orb_stop_first_flat_at_close_and_daily_bars():
    d = flat_day("2024-03-05")
    d.iloc[6] = [100.0, 100.3, 99.85, 100.0, 1.0]          # breaks up AND reaches the stop in the same bar
    t = strategies.get("OpeningRangeBreakout")().run(d).trades
    assert len(t) == 1 and t[0].exit_reason == "stop" and t[0].exit_price == pytest.approx(99.9)
    e = flat_day("2024-03-06")
    e.iloc[11:] = [[99.8, 99.85, 99.75, 99.8, 1.0]] * (len(e) - 11)    # after the break: below the stop
    e.iloc[10] = [100.0, 100.0, 99.8, 99.85, 1.0]            # short break, then drifts: closed at the close
    t = strategies.get("OpeningRangeBreakout")(rr=0).run(e).trades
    assert t[0].side == -1 and t[0].exit_reason == "end of day" and t[0].exit_date.strftime("%H:%M") == "15:55"
    assert strategies.get("OpeningRangeBreakout")(allow_short=False).run(e).trades == []
    c = synthetic_prices(n_days=300, seed=1)
    daily = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})
    assert strategies.get("OpeningRangeBreakout")().run(daily).trades == []


def test_ts_momentum_only_changes_at_month_starts():
    c = synthetic_prices(n_days=1500, seed=2)
    bars = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})
    pos = strategies.get("TimeSeriesMomentum")().run(bars).positions
    changes = pos.index[pos.diff().fillna(0).ne(0)]
    months = pd.Series(bars.index.to_period("M"))
    first = set(bars.index[(months != months.shift(1)).to_numpy()])
    assert len(changes) and set(changes) <= first
    with pytest.raises(ValueError):
        strategies.get("TimeSeriesMomentum")(lookback_months=1, skip_months=1)


def test_index_dip_rules():
    c = synthetic_prices(n_days=1500, seed=3)
    bars = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c * (1 + 0.009 * np.sin(np.arange(1500))),
                         "volume": 1.0})
    pos = strategies.get("IndexDip")(trend_len=0, max_hold=3).run(bars).positions
    runs = (pos.diff().fillna(pos) != 0).cumsum()[pos > 0]
    assert pos.max() == 1.0 and runs.value_counts().max() <= 3                # max_hold respected


@pytest.mark.parametrize("name, kw", [("IndexDip", {}), ("IndexDip", {"signal": "rsi2", "trend_len": 50}),
                                      ("TimeSeriesMomentum", {"lookback_months": 3}),
                                      ("OpeningRangeBreakout", {"range_minutes": 15})])
def test_no_lookahead(name, kw):
    if name == "OpeningRangeBreakout":
        rng = np.random.default_rng(5)
        days = [flat_day(d) for d in pd.bdate_range("2024-03-04", periods=6).strftime("%Y-%m-%d")]
        bars = pd.concat(days)
        bars["close"] = bars["close"] + rng.normal(0, 0.15, len(bars)).cumsum() * 0.1
        bars["high"] = bars[["open", "close"]].max(axis=1) + 0.05
        bars["low"] = bars[["open", "close"]].min(axis=1) - 0.05
    else:
        c = synthetic_prices(n_days=800, seed=4)
        bars = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})
    assert check_no_lookahead(strategies.get(name)(**kw), bars, checks=25) == []


def two_days(close_day1=100.0, day2_10am=101.0, day2_1530=101.0, day2_close=101.5, tz="America/New_York"):
    """Day 1 flat at close_day1; day 2 rises to day2_10am by 10:00, sits until 15:30, then moves."""
    frames = []
    for d, path in (("2024-03-04", None), ("2024-03-05", True)):
        idx = pd.date_range(f"{d} 09:30", periods=78, freq="5min", tz=tz)
        px = np.full(78, close_day1)
        if path:
            px[5:] = day2_10am                       # bar ending 10:00 closes at day2_10am
            px[71:] = day2_1530                      # bar ending 15:30 (index 71)
            px[77] = day2_close                      # last bar (15:55-16:00)
        frames.append(pd.DataFrame({"open": px, "high": px + 0.01, "low": px - 0.01, "close": px, "volume": 1.0}, index=idx))
    return pd.concat(frames)


def test_intraday_momentum_trades_the_last_half_hour():
    bars = two_days()
    pos = strategies.get("IntradayMomentum")().run(bars).positions
    held = pos[pos != 0]
    assert set(held) == {1.0}                                          # up signal: long
    assert held.index[0].strftime("%H:%M") == "15:25" and held.index[-1].strftime("%H:%M") == "15:50"
    down = strategies.get("IntradayMomentum")().run(two_days(day2_10am=99.0, day2_1530=99.0)).positions
    assert set(down[down != 0]) == {-1.0}
    assert (strategies.get("IntradayMomentum")(allow_short=False).run(two_days(day2_10am=99.0)).positions == 0).all()
    assert (strategies.get("IntradayMomentum")(min_move_pct=2.0).run(bars).positions == 0).all()   # +1% < 2%
    from quantlab.backtest import simulate
    from quantlab.costs import flat
    r = simulate(bars, strategies.get("IntradayMomentum")().run(bars), costs=flat(0).prepare(bars)).returns
    assert r.sum() == pytest.approx(101.5 / 101.0 - 1)                 # earned exactly 15:30 -> 16:00
    assert check_no_lookahead(strategies.get("IntradayMomentum")(), bars, checks=40) == []


def test_orb_sessions_use_their_own_clock():
    d = flat_day("2024-03-04")                                        # 78 bars from 9:30
    berlin = d.copy()
    berlin.index = pd.date_range("2024-03-04 09:00", periods=78, freq="5min", tz="Europe/Berlin").tz_convert("America/New_York")
    berlin.iloc[6] = [100.0, 100.3, 99.95, 100.3, 1.0]               # 09:30 Berlin bar breaks the range
    berlin.iloc[7:] = [[100.4, 100.45, 100.35, 100.4, 1.0]] * (len(berlin) - 7)
    t = strategies.get("OpeningRangeBreakout")(session="Europe").run(berlin).trades
    assert len(t) == 1 and t[0].entry_date.tz_convert("Europe/Berlin").strftime("%H:%M") == "09:30"
    assert strategies.get("OpeningRangeBreakout")(session="US").run(berlin).trades == []   # wrong clock: no full US range


def test_orb_skips_and_marks_fomc_days():
    import numpy as np
    import pandas as pd
    from quantlab import strategies
    days = pd.bdate_range("2024-09-16", "2024-09-20")                      # FOMC decision on 2024-09-18
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(days.values, len(times))) + np.tile(times, len(days))).tz_localize(
        "America/New_York")
    step = np.tile(np.r_[np.zeros(12), np.linspace(0, 3, len(times) - 12)], len(days))   # breaks up after 10:30
    c = 100 + step
    bars = pd.DataFrame({"open": c, "high": c + 0.05, "low": c - 0.05, "close": c, "volume": 1.0}, index=idx)
    ORB = strategies.get("OpeningRangeBreakout")
    keep = ORB(range_minutes=60, rr=0).run(bars)
    skip = ORB(range_minutes=60, rr=0, skip_fomc=True).run(bars)
    day = lambda trades: {t.entry_date.date() for t in trades}
    fomc = pd.Timestamp("2024-09-18").date()
    assert fomc in day(keep.trades) and fomc not in day(skip.trades)
    assert len(skip.trades) == len(keep.trades) - 1
    assert any(m.text.startswith("FOMC") for m in keep.marks)


def _long_day(day):
    """Range 99.9-100.1 (9:30-10:00), long break at 10:00 (entry 100.1, risk 0.2), then a run-up and fall."""
    d = flat_day(day)
    d.iloc[6] = [100.0, 100.15, 99.95, 100.12, 1.0]                 # 10:00 bar: breaks up
    d.iloc[7:] = [[100.6, 100.65, 100.55, 100.6, 1.0]] * (len(d) - 7)
    d.iloc[8] = [100.6, 100.7, 100.55, 100.6, 1.0]                  # best price 100.7 (3R)
    d.iloc[12] = [100.6, 100.6, 100.0, 100.05, 1.0]                 # 10:30: falls back to 100.0
    d.iloc[13:] = [[100.05, 100.1, 100.0, 100.05, 1.0]] * (len(d) - 13)
    return d


def test_orb_breakeven_trailing_and_time_exit():
    ORB = strategies.get("OpeningRangeBreakout")
    d = _long_day("2024-03-07")
    plain = ORB(rr=0).run(d).trades[0]
    assert plain.exit_reason == "end of day" and plain.exit_price == pytest.approx(100.05)
    be = ORB(rr=0, breakeven_r=1).run(d).trades[0]                   # stop moved to 100.1 after the run-up
    assert be.exit_reason == "stop" and be.exit_price == pytest.approx(100.1)
    tr = ORB(rr=0, trail_r=1).run(d).trades[0]                       # stop 1R (0.2) behind the best 100.7
    assert tr.exit_reason == "stop" and tr.exit_price == pytest.approx(100.5)
    assert tr.exit_date.strftime("%H:%M") == "10:30"
    calm = flat_day("2024-03-11")
    calm.iloc[6] = [100.0, 100.15, 99.95, 100.12, 1.0]
    calm.iloc[7:] = [[100.3, 100.35, 100.25, 100.3, 1.0]] * (len(calm) - 7)
    t = ORB(rr=0, exit_time="12:00").run(calm).trades[0]
    assert t.exit_reason == "time exit" and t.exit_date.strftime("%H:%M") == "11:55"
    late = flat_day("2024-03-12")
    late.iloc[60] = [100.0, 100.3, 99.95, 100.2, 1.0]                # breaks at 14:30: after "Exit by"
    assert ORB(rr=0, exit_time="14:00").run(late).trades == []
    assert len(ORB(rr=0).run(late).trades) == 1


def test_orb_entry_options():
    ORB = strategies.get("OpeningRangeBreakout")
    # candle-close entry: the 10:00 bar pokes above the range but closes inside; 10:05 closes above
    d = flat_day("2024-03-13")
    d.iloc[6] = [100.0, 100.2, 99.95, 100.05, 1.0]
    d.iloc[7] = [100.05, 100.25, 100.0, 100.2, 1.0]
    d.iloc[8:] = [[100.2, 100.25, 100.15, 100.2, 1.0]] * (len(d) - 8)
    t = ORB(rr=0, entry="candle close").run(d).trades[0]
    assert t.entry_price == pytest.approx(100.2) and t.entry_date.strftime("%H:%M") == "10:05"
    assert ORB(rr=0).run(d).trades[0].entry_date.strftime("%H:%M") == "10:00"
    # with the gap: day 2 opens below day 1's close, so only the short side is allowed
    two = pd.concat([flat_day("2024-03-14"), flat_day("2024-03-15", px=99.0)])
    two.loc["2024-03-15 10:00":"2024-03-15 10:00"] = [[99.0, 99.3, 98.95, 99.2, 1.0]]     # upside break
    assert [x.side for x in ORB(rr=0).run(two).trades] == [1]
    assert ORB(rr=0, direction="with the gap").run(two).trades == []
    # second chance: long stopped at the range low, then short from there
    r = flat_day("2024-03-18")
    r.iloc[6] = [100.0, 100.15, 99.95, 100.12, 1.0]
    r.iloc[7] = [100.05, 100.05, 99.85, 99.86, 1.0]                  # stop at 99.9 -> reverse short at 99.9
    r.iloc[8:] = [[99.6, 99.65, 99.55, 99.6, 1.0]] * (len(r) - 8)
    t = ORB(rr=0, reverse=True).run(r).trades
    assert [x.side for x in t] == [1, -1] and t[1].entry_price == pytest.approx(99.9)
    assert t[1].stop == pytest.approx(100.1) and t[1].exit_reason == "end of day"
    assert len(ORB(rr=0).run(r).trades) == 1
