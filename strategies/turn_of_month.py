"""Turn of the month: hold a stock index over the last day(s) of a month and the first days of
the next one.

A long-documented calendar effect (Ariel 1987; Lakonishok & Smidt 1988; McConnell & Xu 2008):
a large share of stock-index returns came on the last trading day of a month and the first three
of the next (pension and salary money flowing in, month-end rebalancing). Textbook window: day -1
to day +3. Decided at the close from the calendar only, so there is no look-ahead: the position is
opened at the close of the trading day before the window and closed at the close of day +3.
"""
import pandas as pd

from quantlab.strategy import Param, Strategy


class TurnOfMonth(Strategy):
    name = "Turn of the month"
    description = "Long a stock index over the last trading day(s) of each month and the first days of the next."
    params = {
        "last_days": Param(1, 1, 5, "Last days of the month held",
                           help="1 = also hold the month's last trading day (bought at the close of the day before)."),
        "first_days": Param(3, 1, 10, "First days of the new month held",
                            help="Sell at the close of this trading day of the new month."),
    }
    guide = """
## In short
Stock indices have historically earned a big share of their returns around the **turn of the
month**: the last trading day and the first few of the next. This strategy is long only then and
in cash the rest of the time (about 4 days a month).

## The rules
- **Buy** at the close of the trading day before the month's last *Last days* trading days.
- **Sell** at the close of the *First days*-th trading day of the new month.
- Business days from the calendar (weekends; exchange holidays are not modelled).

## When it tends to work
- Broad stock indices (S&P 500, Nasdaq, DAX). In the market only ~20% of the time.

## Watch out
- Positions are held overnight: on CFDs (FTMO) each night costs a swap. Judge it after swaps.
- A known, published effect: check that it still works in recent years.
"""

    def compute(self, bars):
        idx = pd.DatetimeIndex(bars.index)
        days = idx.tz_localize(None).normalize() if idx.tz is not None else idx.normalize()
        k = int(self.last_days)
        pos, state, month, count = [], 0.0, None, 0
        for d in days:
            if state:
                if d.month != month:
                    count += 1                                   # trading days seen in the new month
                if count >= int(self.first_days):
                    state = 0.0
            if not state and (d + pd.offsets.BDay(k)).month == d.month and (d + pd.offsets.BDay(k + 1)).month != d.month:
                state, month, count = 1.0, d.month, 0             # the window starts tomorrow
            pos.append(state)
        return pd.Series(pos, index=bars.index)
