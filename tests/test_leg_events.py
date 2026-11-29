"""Leg events on hand-made candles where the right answer is known."""
import pandas as pd
import pytest

from quantlab import leg_events as L

FIVE_MIN = [
    # 15-minute candle 0 (red): low 99.5 -> the up leg's start
    (101, 101, 100.5, 100.6), (100.6, 100.7, 99.5, 99.8), (99.8, 100.2, 99.7, 100.0),
    # 1 and 2 (green): up to 104 -> the up leg's end
    (100, 101, 99.9, 101), (101, 102, 100.9, 102), (102, 102.5, 101.8, 102.4),
    (102.4, 103, 102.3, 103), (103, 104, 102.9, 103.9), (103.9, 104, 103.7, 103.8),
    # 3 (red): the leg becomes KNOWN at its close; price still above 50% (101.75)
    (103.8, 103.9, 103.5, 103.6), (103.6, 103.7, 103.5, 103.6), (103.6, 103.7, 103.5, 103.55),
    # 4 (red): back to 50% in its 2nd five-minute candle -> the event
    (103.55, 103.6, 102.5, 102.6), (102.6, 102.7, 101.6, 101.7), (101.7, 101.9, 101.6, 101.8),
    # 5 (green): reaches the end (104) first -> "end"
    (101.8, 103, 101.7, 102.9), (102.9, 104.3, 102.8, 104.2), (104.2, 104.4, 104.1, 104.3),
]


def bars(rows=FIVE_MIN):
    idx = pd.date_range("2026-03-02 09:30", periods=len(rows), freq="5min", tz="America/New_York")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1.0
    return df


def test_up_leg_retraces_to_50_and_reaches_its_end():
    ev = L.events(bars(), leg_tf="15m", context_tf="1d", days=1)
    up = ev[ev.direction == "up"].iloc[0]
    assert (up.start, up.end, up.mid) == (99.5, 104.0, 101.75)
    assert up.time == bars().index[13]                     # 2nd five-minute candle of 15m candle 4
    assert up.outcome == "end" and up.bars_to_outcome == 3
    assert up.risk_bp == pytest.approx(2.25 / 101.75 * 1e4)


def test_start_first_is_a_loss_and_same_candle_is_unclear():
    rows = FIVE_MIN[:15] + [(101.8, 101.9, 99.0, 99.2)] + [(99.2, 99.5, 98.5, 99.0)] * 2    # falls to the start
    up = L.events(bars(rows), "15m", "1d", 1).query("direction == 'up'").iloc[0]
    assert up.outcome == "start"
    rows = FIVE_MIN[:12] + [(103.55, 103.6, 102.5, 102.6), (102.6, 102.7, 99.0, 99.4)] + [(99.4, 99.6, 99.2, 99.3)] * 4
    up = L.events(bars(rows), "15m", "1d", 1).query("direction == 'up'").iloc[0]
    assert up.outcome == "unclear"                         # touched 50% and the start in one candle


def test_no_event_when_the_leg_extends_first():
    rows = FIVE_MIN[:12] + [(103.55, 104.5, 103.5, 104.4)] * 3 + [(104.4, 104.5, 101.0, 101.2)] * 3
    ev = L.events(bars(rows), "15m", "1d", 1)
    assert not ((ev.direction == "up") & (ev.start == 99.5)).any()


def test_summary_counts_and_r():
    ev = L.events(bars(), "15m", "1d", 1)
    ev["time"] = pd.Timestamp("2025-03-02 10:00", tz="America/New_York")
    s = L.summarize(ev, cost_bp=0.0)
    row = s.loc[("B 2025+", "all")]
    assert row["decided"] >= 1 and 0 <= row["end first %"] <= 100
    assert "end first %" in L.show(s)
