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
    # long at 100.1 (10:30). 10:40 dips to 100.0 (through the 1 bp stop at 100.09, not the 2 bp one at
    # 100.08? no: 100.0 is through both) and later the market runs to the target 100.3 -> "today" wins
    rows = [(100.05, 100.15, 100.05, 100.12), (100.12, 100.14, 100.11, 100.13), (100.13, 100.13, 100.0, 100.05),
            (100.05, 100.35, 100.05, 100.3)]
    T = R.trades(one_day(rows)).set_index("variant")
    assert T.loc["today", "why"] == "target" and T.loc["today", "exit"] == pytest.approx(100.3)
    for v, b in (("retest exit 15m, 1 bp", 1e-4), ("retest exit 15m, 2 bp", 2e-4)):
        assert T.loc[v, "why"] == "retest exit" and T.loc[v, "exit"] == pytest.approx(100.1 * (1 - b))
    # a shallow dip to 100.085: through the 1 bp stop (100.08999), not the 2 bp one (100.07998)
    shallow = [rows[0], rows[1], (100.13, 100.13, 100.085, 100.1), (100.1, 100.35, 100.09, 100.3)]
    T = R.trades(one_day(shallow)).set_index("variant")
    assert T.loc["retest exit 15m, 1 bp", "why"] == "retest exit" and T.loc["retest exit 15m, 2 bp", "why"] == "target"
    # the same dip at 11:00 (after the 15 minutes): only the all-day edge stop reacts
    late = [rows[0]] + [rows[1]] * 5 + [rows[2], rows[3]]
    T = R.trades(one_day(late)).set_index("variant")
    assert T.loc["retest exit 15m, 1 bp", "why"] == "target" and T.loc["edge stop all day 1 bp", "why"] == "retest exit"
    # the entry candle closes back through the edge stop: out at the next candle's open
    back = [(100.05, 100.15, 100.05, 100.06), (100.07, 100.2, 100.05, 100.15)] + rows[3:]
    T = R.trades(one_day(back)).set_index("variant")
    assert T.loc["retest exit 15m, 1 bp", "exit"] == pytest.approx(100.07)
    s = R.summary(T.reset_index().assign(period="A"), cost=1.9)
    assert s.loc[("edge stop all day 1 bp", "A"), "retest exits %"] == 100
