"""Exit-on-retest: 'today' equals the robot; the edge stop works only inside its window."""
import numpy as np
import pandas as pd
import pytest

from quantlab import orb_retest_exit as R
from quantlab import strategies
from tests.test_orb_limit import market, one_day


def test_today_matches_the_robot():
    bars = market()
    robot = strategies.get("OpeningRangeBreakout")(range_minutes=60, rr=1.0, skip_fomc=True).run(bars).trades
    T = R.trades(bars)
    mine = T[T.variant == "today"].reset_index(drop=True)
    assert len(mine) == len(robot) > 40
    for x, (_, y) in zip(robot, mine.iterrows()):
        assert x.entry_price == pytest.approx(y.entry) and x.exit_price == pytest.approx(y.exit)


def test_retest_exit_window():
    # long at 100.1 (10:30); at 10:40 it dips through 100.1 -> the 15m variant exits ~100.1;
    # later the market runs to the target 100.3 -> "today" wins
    rows = [(100.05, 100.15, 100.05, 100.12), (100.12, 100.14, 100.11, 100.13), (100.13, 100.13, 100.0, 100.05),
            (100.05, 100.35, 100.05, 100.3)]
    T = R.trades(one_day(rows)).set_index("variant")
    assert T.loc["today", "why"] == "target" and T.loc["today", "exit"] == pytest.approx(100.3)
    assert T.loc["retest exit 15m", "why"] == "retest exit"
    assert T.loc["retest exit 15m", "exit"] == pytest.approx(100.1 * (1 - 0.25e-4))
    # the same dip at 11:00 (after the 15 minutes): only the all-day edge stop reacts
    late = [rows[0]] + [rows[1]] * 5 + [rows[2], rows[3]]
    T = R.trades(one_day(late)).set_index("variant")
    assert T.loc["retest exit 15m", "why"] == "target" and T.loc["edge stop all day", "why"] == "retest exit"
    s = R.summary(T.reset_index().assign(period="A"), cost=1.9)
    assert s.loc[("edge stop all day", "A"), "retest exits %"] == 100
