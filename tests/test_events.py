"""Event calendars and the ORB event-day labels."""
import pandas as pd
import pytest

from quantlab import events as EV
from quantlab import orb_events as OE


def test_fomc_calendar_is_complete():
    ev = EV.load()
    f = ev[ev.event == "FOMC"]
    per_year = f.groupby(f.date.dt.year).size()
    assert (per_year.loc[2016:2026] == 8).all()                           # 8 scheduled meetings a year
    for d in ("2016-12-14", "2022-03-16", "2022-06-15", "2024-09-18"):     # known decisions
        assert pd.Timestamp(d) in set(f.date)
    assert pd.Timestamp("2020-03-15") in set(ev.loc[ev.event == "FOMC_UNSCHEDULED", "date"])


def test_parse_saved_bls_pages(tmp_path):
    html = ('<li><a href="/news.release/archives/cpi_01132026.htm">CPI for December 2025</a></li>'
            '<li><a href="/news.release/archives/cpi_12102025.htm">CPI for November 2025</a></li>'
            '<a href="https://www.bls.gov/news.release/archives/empsit_01092026.htm">Employment Situation</a>')
    p = tmp_path / "saved.htm"
    p.write_text(html, encoding="utf-8")
    counts = EV.import_bls([p], events_dir=tmp_path)
    assert counts == {"CPI": 2, "NFP": 1}
    cpi = pd.read_csv(tmp_path / "cpi.csv")
    assert list(cpi.date) == ["2025-12-10", "2026-01-13"]
    (tmp_path / "fomc.csv").write_text("date,event,meeting\n2026-01-28,FOMC,x\n", encoding="utf-8")
    assert set(EV.load(tmp_path).event) == {"CPI", "NFP", "FOMC"}


def test_day_labels_and_summary():
    ev = pd.DataFrame({"date": pd.to_datetime(["2025-03-19", "2025-03-12", "2025-03-07"]),
                       "event": ["FOMC", "CPI", "NFP"]})
    days = pd.to_datetime(["2025-03-19", "2025-03-20", "2025-03-12", "2025-03-07", "2025-03-10", "2019-05-01"])
    T = pd.DataFrame({"day": days, "side": 1, "gross_bp": [10, -5, 3, 4, 1, 2.0]})
    L = OE.label_days(T, ev)
    assert list(L["day type"]) == ["FOMC day", "day after FOMC", "CPI day", "NFP day", "normal day", "normal day"]
    s = OE.summarize(L, cost_bp=1.0)
    assert s.loc["FOMC day", "B edge bp"] == 10 and s.loc["any event day", "B trades"] == 3
    assert s.loc["all days", "A trades"] == 1 and "edge bp" in OE.show(s)
