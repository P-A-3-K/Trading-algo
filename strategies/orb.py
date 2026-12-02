"""Opening range breakout (ORB): trade the break of the first minutes' high or low.

Every trading day, regular hours only (9:30-16:00 New York):
  * Opening range: the high and low of the first `range_minutes` (e.g. 9:30-10:00).
  * Entry: the first time price trades ABOVE the range high (long) or BELOW the range low
    (short), at that level (a stop order); at the open of the bar if it gaps through.
  * Stop: the other side of the range, or its middle.
  * Target: entry +/- rr x the distance to the stop (0 = no target).
  * Optional exits (R = the first distance from entry to stop): move the stop to the entry once
    the trade is `breakeven_r` R in profit; trail the stop `trail_r` R behind the best price
    since entry; or close at `exit_time` instead of the session close. Stop moves use only bars
    that have finished (from the next bar on).
  * Exit at the stop / target, otherwise at the close of the last regular-hours bar.
  * One trade per day. If a bar touches both the entry and the stop, the stop is assumed
    (cautious). Size: risk `risk_pct` % of the account on the stop distance (max 100%).
Needs intraday candles shorter than the range (5m or 15m for a 30-minute range).
"""
import numpy as np
import pandas as pd

from quantlab.strategy import Param, Strategy

OPEN, CLOSE = 9 * 60 + 30, 16 * 60
# Trading sessions on their own exchange's clock: (time zone, open, close) in minutes
SESSIONS = {
    "US": ("America/New_York", 9 * 60 + 30, 16 * 60),        # US100, US500, US2000, SPY, QQQ...
    "Europe": ("Europe/Berlin", 9 * 60, 17 * 60 + 30),       # GER40, EU50, FRA40 (Xetra / Eurex hours)
    "London": ("Europe/London", 8 * 60, 16 * 60 + 30),       # UK100
    "Tokyo": ("Asia/Tokyo", 9 * 60, 15 * 60),                # JP225 (lunch break ignored)
    "Asia-London": ("Europe/London", 0, 16 * 60 + 30),      # FX / gold: the night's (Asian) range from
}                                                            # midnight London, traded until 16:30 London


TREND_DAYS = 50        # "with the trend": price at the end of the range vs the last 50 daily closes' average
NARROW_DAYS = 20       # "only narrow ranges": narrower than the median of the last 20 days' ranges


def _hhmm(text: str) -> int:
    return int(text[:2]) * 60 + int(text[3:])


def fomc_days() -> set:
    """Scheduled FOMC decision days (dates) from the repo's events/fomc.csv."""
    try:
        from quantlab.events import load
        ev = load()
        return {d.date() for d in ev.loc[ev.event == "FOMC", "date"]}
    except Exception:
        return set()


class OpeningRangeBreakout(Strategy):
    name = "Opening range breakout"
    description = ("Intraday: trade the first break of the opening range's high or low, stop at the "
                   "other side (or middle), target at a reward:risk multiple, flat at the close.")
    params = {
        "session": Param("US", choices=tuple(SESSIONS), label="Session",
                         help="Whose opening range: US 9:30-16:00 New York, Europe 9:00-17:30 Frankfurt, "
                              "London 8:00-16:30, Tokyo 9:00-15:00, each on its own local clock."),
        "range_minutes": Param(30, 5, 600, "Opening range (minutes)", step=5,
                               help="How long after 9:30 the range is measured. Use candles shorter than this (5m or 15m)."),
        "rr": Param(2.0, 0.0, 10.0, "Take profit (reward:risk, 0 = none)", step=0.5,
                    help="Target = entry + this x (entry - stop). 0: no target, hold to the stop or the close."),
        "stop_at": Param("other side", choices=("other side", "middle"), label="Stop at",
                         help="other side: stop at the opposite edge of the range (wider). middle: halfway (tighter, bigger size)."),
        "allow_short": Param(True, label="Also trade downside breaks",
                             help="Yes: short a break below the range low. No: long breaks only."),
        "risk_pct": Param(1.0, 0.1, 10.0, "Risk per trade (% of account)", step=0.1,
                          help="Size so the stop loses about this % of the account (max 100% invested)."),
        "entry": Param("touch", choices=("touch", "candle close"), label="Enter on",
                       help="touch: a stop order at the range edge. candle close: only once a candle CLOSES outside "
                            "the range, at that close (fewer false breaks, later and worse price)."),
        "direction": Param("both", choices=("both", "with the gap", "with the trend"), label="Direction",
                           help="with the gap: only the side of today's opening gap vs yesterday's close. with the "
                                "trend: long only above the 50-day average close, short only below."),
        "narrow_only": Param(False, label="Only narrow ranges",
                             help="Trade only days whose opening range is narrower than the median of the last 20 days."),
        "reverse": Param(False, label="Second chance (reverse once)",
                         help="If the first trade is stopped out, take the opposite break once, stop at the far edge."),
        "entry_until": Param("none", choices=("none", "12:00", "13:00", "14:00"), label="No new trades after",
                             help="Ignore breakouts after this time (session clock)."),
        "breakeven_r": Param(0.0, 0.0, 5.0, "Stop to entry after (x risk, 0 = off)", step=0.25,
                             help="Once the trade has been this many times its risk in profit, the stop moves to the entry price."),
        "trail_r": Param(0.0, 0.0, 5.0, "Trailing stop (x risk, 0 = off)", step=0.25,
                         help="The stop follows the best price since entry at this many times the first risk (it never moves back)."),
        "exit_time": Param("close", choices=("close", "12:00", "13:00", "14:00", "15:00"), label="Exit by",
                           help="Close the trade at this time on the session's clock instead of at the session close."),
        "skip_fomc": Param(False, label="Skip FOMC days",
                           help="Yes: no trade on scheduled FOMC decision days (US session only: the 14:00 New York "
                                "decision lands inside the trade). FOMC days are marked on the chart either way."),
    }
    guide = """
## In short
The first half hour of the US session sets a range. A break out of it often starts the day's
move. This strategy trades that **first break**, with a stop on the other side, and is always
**flat by the close**: no overnight risk, which suits prop-firm rules.

## The rules
- **Session**: US (9:30-16:00 New York), Europe (9:00-17:30 Frankfurt), London (8:00-16:30) or Tokyo (9:00-15:00), on that market's own clock, daylight saving included.
- **Asia-London** (FX, gold): the range starts at midnight London; with *Opening range* 480 it is the whole Asian session (0:00-8:00), and its break is traded until 16:30 London ("London breakout").
- **Range**: high and low of the session's bars in the first *Opening range* minutes (9:30 to 10:00 for 30 in the US).
- **Entry**: the first bar after the range that trades above the high (long) or below the low (short; if allowed). Filled at the range edge, or at the bar's open if it gapped past it.
- **Stop**: the other side of the range, or its middle. **Target**: *RR* x the risk (0 = none).
- **Exit**: at the stop or target during the day; otherwise at the close of the last regular-hours bar.
- One trade per day; pre-market and after-hours bars are ignored.
- If one bar touches both the entry and the stop, the stop is assumed (cautious).

## Settings
- **Opening range**: 15-60 minutes is typical. Needs candles shorter than the range: use 5m (or 15m for 30-60).
- **Stop at middle**: tighter stop, so a bigger position at the same risk: more wins cut off by noise, bigger wins.
- **RR**: 0 holds winners to the close (lets trend days run).
- **Enter on / Direction / Only narrow ranges / Second chance / No new trades after**: entry ideas (defaults = plain ORB).
- **Stop to entry / Trailing stop** (in multiples of the first risk) and **Exit by**: other ways to take profits; 0 / close = off.

## When it tends to work
- Trend days in liquid index ETFs (SPY, QQQ, IWM) and big stocks.

## When it struggles
- Range days: the break fails and reverses into the stop. Costs on many small trades.

## Watch out
- Yahoo keeps only 60 days of 5m candles: connect Alpaca (Data page) for years of history.
- Lines on the chart: the opening range (high/low), and the trade's stop and target.
- **Skip FOMC days**: our tests showed ORB loses on Fed decision days (the 14:00 decision whips price inside the trade). FOMC days are marked "FOMC" on the chart.
"""

    def compute(self, bars):
        idx = bars.index
        n = len(bars)
        rng_hi, rng_lo, stop_line, tgt_line = (np.full(n, np.nan) for _ in range(4))
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or n < 2:
            self._lines(bars, rng_hi, rng_lo, stop_line, tgt_line)
            return None                                  # daily candles: no opening range, no trades
        o, h, l, c = (bars[k].to_numpy(dtype=float).tolist() for k in ("open", "high", "low", "close"))
        tz, OPEN, CLOSE = SESSIONS[self.session]
        local = idx.tz_convert(tz)                                  # the session's own clock
        minutes = (local.hour * 60 + local.minute).to_numpy()
        step = int(pd.Series(idx[1:] - idx[:-1]).median().total_seconds() // 60) or 5
        regular = (minutes >= OPEN) & (minutes < CLOSE)
        in_range = regular & (minutes + step <= OPEN + self.range_minutes)     # bar ENDS within the range
        day = pd.factorize(pd.Index(local.date))[0]
        rr, risk_pct, shorts, mid = self.rr, self.risk_pct, self.allow_short, self.stop_at == "middle"
        be_r, trail_r = float(self.breakeven_r), float(self.trail_r)
        exit_min = CLOSE if self.exit_time == "close" else _hhmm(self.exit_time)

        reg_idx = np.flatnonzero(regular)
        if not len(reg_idx):
            self._lines(bars, rng_hi, rng_lo, stop_line, tgt_line)
            return None
        # FOMC decision days (New York dates; the decision is inside the US session only)
        fomc = fomc_days() if self.session == "US" else set()
        # Walk day by day through regular-hours bars only
        bounds = np.flatnonzero(np.diff(day[reg_idx])) + 1
        chunks = np.split(reg_idx, bounds)
        closes = [c[ch[-1]] for ch in chunks]                  # each day's last regular close
        widths = []                                            # each day's range height (share of price)
        for ch in chunks:
            rb = [i for i in ch if in_range[i]]
            hh = max(h[i] for i in rb) if rb else np.nan
            ll = min(l[i] for i in rb) if rb else np.nan
            ok = bool(rb) and minutes[rb[-1]] + step == OPEN + self.range_minutes and hh > ll
            widths.append((hh - ll) / ((hh + ll) / 2) if ok else np.nan)
        until = exit_min if self.entry_until == "none" else min(exit_min, _hhmm(self.entry_until))
        close_entry = self.entry == "candle close"

        def new(i, side, entry, stop):
            risk = abs(entry - stop)
            if risk <= 0 or (stop - entry) * side >= 0:
                return None                                    # already past the stop
            return {"t": i, "side": side, "entry": entry, "stop": stop, "size": min(1.0, risk_pct / 100 / (risk / entry)),
                    "target": entry + side * rr * risk if rr > 0 else None, "risk": risk, "best": entry}

        for k, chunk in enumerate(chunks):
            if fomc and local[chunk[0]].date() in fomc:
                self.mark(idx[chunk[0]], h[chunk[0]], "high", 3, "FOMC" + (" (skipped)" if self.skip_fomc else ""))
                if self.skip_fomc:
                    continue
            r_bars = [i for i in chunk if in_range[i]]
            if not r_bars or minutes[r_bars[-1]] + step != OPEN + self.range_minutes:
                continue                                 # range incomplete (late open, missing bars)
            hi = max(h[i] for i in r_bars)
            lo = min(l[i] for i in r_bars)
            if hi <= lo:
                continue
            # Entry filters: only what is known when the range is complete
            allowed = {1, -1} if shorts else {1}
            if self.direction == "with the gap":
                gap = o[chunk[0]] - closes[k - 1] if k else 0.0
                allowed &= {1} if gap > 0 else ({-1} if gap < 0 else set())
            elif self.direction == "with the trend":
                if k < TREND_DAYS:
                    continue
                allowed &= {1} if c[r_bars[-1]] > np.mean(closes[k - TREND_DAYS:k]) else {-1}
            if self.narrow_only:
                past = [w for w in widths[max(0, k - NARROW_DAYS):k] if w == w]
                if len(past) < NARROW_DAYS // 2 or not widths[k] < np.median(past):
                    continue
            after = [i for i in chunk if not in_range[i]]
            if not after or not allowed:
                continue
            trade, done, can_reverse = None, False, bool(self.reverse)
            for i in after:
                rng_hi[i], rng_lo[i] = hi, lo
                if done:
                    continue
                fresh = False
                if trade is None:
                    if minutes[i] >= until:
                        break                            # no new trades after "No new trades after" / "Exit by"
                    side = entry = None
                    if close_entry:                      # a candle must CLOSE outside the range
                        if c[i] > hi and 1 in allowed:
                            side, entry = 1, c[i]
                        elif c[i] < lo and -1 in allowed:
                            side, entry = -1, c[i]
                    else:
                        up, down = h[i] > hi and 1 in allowed, l[i] < lo and -1 in allowed
                        if up and down:                  # both edges in one bar: take the one nearer the open
                            side = 1 if abs(o[i] - hi) <= abs(o[i] - lo) else -1
                        elif up:
                            side = 1
                        elif down:
                            side = -1
                        if side:
                            entry = max(o[i], hi) if side > 0 else min(o[i], lo)
                    if not side:
                        continue
                    trade = new(i, side, entry, (hi + lo) / 2 if mid else (lo if side > 0 else hi))
                    if trade is None:
                        break                            # gapped past the stop already: no trade today
                    fresh = True
                side, stop, target = trade["side"], trade["stop"], trade["target"]
                px = why = None
                if fresh and close_entry:
                    pass                                 # entered at the close: the bar is over
                elif fresh:                              # the entry bar itself: stop first (cautious)
                    if (side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop):
                        px, why = stop, "stop"
                    elif target is not None and ((side > 0 and h[i] >= target) or (side < 0 and l[i] <= target)):
                        px, why = target, "target"
                elif side > 0:
                    if o[i] <= stop: px, why = o[i], "stop (gap)"
                    elif l[i] <= stop: px, why = stop, "stop"
                    elif target is not None and h[i] >= target: px, why = max(o[i], target), "target"
                else:
                    if o[i] >= stop: px, why = o[i], "stop (gap)"
                    elif h[i] >= stop: px, why = stop, "stop"
                    elif target is not None and l[i] <= target: px, why = min(o[i], target), "target"
                if px is not None:
                    self._close(trade, idx, i, px, why)
                    trade, done = None, True
                    if why.startswith("stop") and can_reverse and -side in allowed and minutes[i] < until:
                        can_reverse = False              # second chance: the other way, stop at the far edge
                        rstop = hi if side > 0 else lo
                        trade = new(i, -side, px, rstop)
                        if trade is not None and ((side < 0 and l[i] <= rstop) or (side > 0 and h[i] >= rstop)):
                            self._close(trade, idx, i, rstop, "stop")      # same bar reaches it too (cautious)
                            trade = None
                        done = trade is None
                    continue
                if exit_min < CLOSE and minutes[i] + step >= exit_min:      # the bar ending at "Exit by"
                    self._close(trade, idx, i, c[i], "time exit")
                    trade, done = None, True
                    continue
                if not (fresh and close_entry):          # that bar's range came before the entry
                    self._move_stop(trade, h[i], l[i], be_r, trail_r)
                stop_line[i] = trade["stop"]
                tgt_line[i] = trade["target"] if trade["target"] is not None else np.nan
            if trade is not None:                        # flat at the close of the last regular bar
                last = after[-1]
                if last + 1 < n or minutes[last] + step >= CLOSE:
                    self._close(trade, idx, last, c[last], "end of day")
                else:                                    # data ends mid-session: still open
                    self.trade(idx[trade["t"]], trade["entry"], trade["side"], trade["size"],
                               stop=trade["stop"], target=trade["target"])
        self._lines(bars, rng_hi, rng_lo, stop_line, tgt_line)
        return None

    @staticmethod
    def _move_stop(trade, high, low, be_r, trail_r):
        """After a finished bar: break-even and trailing stop (the stop only ever tightens)."""
        side, entry, risk = trade["side"], trade["entry"], trade["risk"]
        trade["best"] = max(trade["best"], high) if side > 0 else min(trade["best"], low)
        new = trade["stop"]
        if be_r > 0 and (trade["best"] - entry) * side >= be_r * risk:
            new = max(new, entry) if side > 0 else min(new, entry)
        if trail_r > 0:
            t = trade["best"] - side * trail_r * risk
            new = max(new, t) if side > 0 else min(new, t)
        trade["stop"] = new

    def _close(self, trade, idx, i, price, why):
        self.trade(idx[trade["t"]], trade["entry"], trade["side"], trade["size"], idx[i], price,
                   trade["stop"], trade["target"], why)

    def _lines(self, bars, hi, lo, stop, tgt):
        self.plot("Range high", pd.Series(hi, index=bars.index), style="step")
        self.plot("Range low", pd.Series(lo, index=bars.index), style="step")
        self.plot("Stop", pd.Series(stop, index=bars.index), style="step")
        self.plot("Take profit", pd.Series(tgt, index=bars.index), style="step")
