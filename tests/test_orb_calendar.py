"""ORB calendar buckets: labels on known dates, and a planted bad weekday is flagged."""
import numpy as np
import pandas as pd

from quantlab import orb_calendar as C


def test_calendar_labels_on_known_days():
    f = C.calendar_facts("2024-01-01", "2024-12-31")
    d = lambda s: f.loc[pd.Timestamp(s)]
    assert d("2024-07-03")["day before holiday"] and d("2024-07-03")["early close"]      # before 4 July
    assert d("2024-07-05")["day after holiday"] and d("2024-07-05")["weekday"] == "Friday"
    assert d("2024-11-29")["early close"] and d("2024-11-29")["day after holiday"]       # after Thanksgiving
    assert d("2024-03-15")["quarterly expiry"] and d("2024-04-19")["options expiry (3rd Fri)"]
    assert not d("2024-04-19")["quarterly expiry"]
    assert d("2024-02-29")["last day of month"] and d("2024-03-01")["first day of month"]
    assert d("2024-12-31")["Christmas - New Year"] and d("2024-08-15")["summer (Jul-Aug)"]
    assert not d("2024-06-18")["day before holiday"] or pd.Timestamp("2024-06-19") not in f.index  # Juneteenth
    assert d("2024-06-20")["day after holiday"]


def test_planted_bad_monday_is_a_candidate():
    facts = C.calendar_facts("2016-06-01", "2026-06-30")
    days = facts.index[facts.index >= "2017-01-01"]
    rng = np.random.default_rng(2)
    T = pd.DataFrame({"day": days, "side": 1, "gross_bp": rng.normal(3, 30, len(days))})
    T.loc[pd.DatetimeIndex(T.day).day_name() == "Monday", "gross_bp"] -= 15
    t = C.table(C.label(T, facts))
    assert t.loc["Monday", "candidate"] and t.loc["Monday", "A t"] < -2
    assert t.loc["ALL TRADES", "A trades"] == (T.day < "2025-01-01").sum()
    assert "CANDIDATE" in C.show(t)


def test_entry_time_slices():
    facts = C.calendar_facts("2016-06-01", "2026-06-30")
    days = facts.index[facts.index >= "2017-01-01"]
    rng = np.random.default_rng(4)
    mins = rng.choice([635, 650, 690, 750, 810], len(days))
    times = (pd.DatetimeIndex(days) + pd.to_timedelta(mins, unit="m")).tz_localize("America/New_York")
    T = pd.DataFrame({"time": times, "day": days, "side": 1, "gross_bp": rng.normal(3, 30, len(days))})
    T.loc[mins >= 780, "gross_bp"] -= 20                         # 13:00-14:00 entries planted as bad
    t = C.table(C.label(T, facts), C.entry_buckets)
    assert t.loc["13:00-14:00", "candidate"] and t.loc["10:30-10:45", "A trades"] > 0
    assert t.loc["ALL TRADES", "A trades"] == sum(t.loc[n, "A trades"] for n, _, _ in C.ENTRY_SLICES)
