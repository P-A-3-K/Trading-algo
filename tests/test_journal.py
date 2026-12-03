"""Trade journal / day replay on made-up candles and a made-up MT5 history (no terminal needed)."""
import json
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from quantlab import fills as F
from quantlab import journal as J
from tests.test_robots import history, srv


def day_bars(day="2026-12-01", breakout="up"):
    """5m candles 8:00-16:25 New York: range 99-101 from 9:30 to 10:30, then a steady move out of it."""
    idx = pd.date_range(f"{day} 08:00", f"{day} 16:25", freq="5min", tz="America/New_York")
    m = idx.hour * 60 + idx.minute
    px = np.full(len(idx), 100.0)
    for i, t in enumerate(m):
        if 570 <= t < 630:
            px[i] = 100 + (0.9 if i % 2 else -0.9)
        elif t >= 630:
            move = min((t - 630) / 20, 3)
            px[i] = 100 + move if breakout == "up" else 100 - move
    return pd.DataFrame({"open": px, "high": px + 0.1, "low": px - 0.1, "close": px, "volume": 1.0},
                        index=idx.tz_convert("UTC"))


def test_backtest_day_range_and_trade():
    bt, rng, fomc = J.backtest_day(day_bars())
    assert rng["high"] == pytest.approx(101.0) and rng["low"] == pytest.approx(99.0)
    assert rng["end"] - rng["start"] == 3600                          # the 60-minute range, 9:30-10:30
    assert bt["side"] == "long" and bt["entry"] == pytest.approx(101.0) and bt["stop"] == pytest.approx(99.0)
    assert bt["target"] == pytest.approx(103.0) and bt["exit by"] == "target" and bt["result R"] == pytest.approx(1.0)
    assert not fomc
    bt, _, _ = J.backtest_day(day_bars(breakout="down"))
    assert bt["side"] == "short" and bt["stop"] == pytest.approx(101.0)


def test_wall_clock_seconds_are_new_york_time():
    t = pd.Timestamp("2026-12-01 15:30", tz="UTC")                      # 10:30 New York (winter)
    assert pd.Timestamp(J.wall(t), unit="s").strftime("%H:%M") == "10:30"


def real_trade(side="long", got=101.02, exit_by="take profit", exit_got=103.0, day="2026-12-01"):
    return pd.DataFrame([{"symbol": "US100.cash", "side": side, "volume": 1.0,
                          "opened": pd.Timestamp(f"{day} 15:50", tz="UTC"), "closed": pd.Timestamp(f"{day} 16:30", tz="UTC"),
                          "entry by": "stop", "entry asked": 101.0, "entry got": got, "exit by": exit_by,
                          "exit asked": 103.0, "exit got": exit_got, "entry slip bp": 2.0, "exit slip bp": 0.0,
                          "result bp": (exit_got / got - 1) * 1e4, "profit": 500.0, "commission": 0.0, "swap": 0.0}])


def test_replay_matches_robot_and_backtest():
    p = J.replay(day_bars(), "US100.cash", "2026-12-01", real_trade(), notes={"2026-12-01|US100.cash": {"text": "hi", "tags": []}})
    assert p["verdict"]["key"] == "same" and p["verdict"]["diffs"]["entry bp"] == pytest.approx(1.98, abs=0.01)
    assert p["candles"][0]["time"] == J.wall(pd.Timestamp("2026-12-01 13:00", tz="UTC"))      # 8:00 New York
    times = [e["t"] for e in p["timeline"]]
    assert times == sorted(times) and [e["kind"] for e in p["timeline"]].count("robot") == 2
    assert p["note"]["text"] == "hi"
    json.dumps(p, allow_nan=False)


@pytest.mark.parametrize("trade,key", [
    (dict(), "same"),
    (dict(got=101.2), "differs"),                                   # ~20 bp worse entry
    (dict(exit_by="robot", exit_got=102.0), "differs"),             # closed early (e.g. the restart bug)
    (dict(side="short", got=99.0, exit_got=98.0), "different"),
])
def test_compare_verdicts(trade, key):
    p = J.replay(day_bars(), "US100.cash", "2026-12-01", real_trade(**trade))
    assert p["verdict"]["key"] == key


def test_one_sided_and_empty_days():
    flat = day_bars()
    flat[["open", "high", "low", "close"]] = 100.0                    # no range (high == low): no trade
    assert J.replay(flat, "US100.cash", "2026-12-01", real_trade())["verdict"]["key"] == "robot_only"
    assert J.replay(day_bars(), "US100.cash", "2026-12-01", None)["verdict"]["key"] == "backtest_only"
    assert J.replay(flat, "US100.cash", "2026-12-01", None)["verdict"]["key"] == "none"
    assert J.replay(None, "US100.cash", "2026-12-01", None)["verdict"]["key"] == "nodata"


def test_real_trips_times_and_saved_copy(tmp_path):
    orders, deals = history()
    trips = J.real_trips(orders, deals)
    assert len(trips) == 2 and trips["opened"][0] == pd.Timestamp("2026-12-01 15:35", tz="UTC")      # 10:35 New York
    path = tmp_path / "trades.csv"
    J.merge_saved(trips, path)
    both = J.merge_saved(trips.iloc[:1], path)                       # seen again: no duplicate
    assert len(both) == 2 and len(J.read_saved(path)) == 2
    assert J.read_saved(tmp_path / "missing.csv").empty


def test_notes_and_entries(tmp_path):
    path = tmp_path / "notes.json"
    n = J.save_note("2026-12-02", "MT5:US100.cash", "closed early", ["robot error", "not a tag"], path=path)
    assert n["tags"] == ["robot error"]
    J.save_note("2026-11-28", "QQQ", "practice day", (), path=path)
    notes = J.load_notes(path)
    assert set(notes) == {"2026-12-02|US100.cash", "2026-11-28|QQQ"}
    orders, deals = history()
    e = J.entries(J.real_trips(orders, deals), notes)
    assert [(x["day"], x["symbol"]) for x in e] == [("2026-12-02", "US100.cash"), ("2026-12-01", "US100.cash"), ("2026-11-28", "QQQ")]
    assert e[0]["note"] == "closed early" and e[0]["profit"] == 800.0 and e[2]["trades"] == 0
    J.save_note("2026-11-28", "QQQ", "", (), path=path)              # empty = delete
    assert "2026-11-28|QQQ" not in J.load_notes(path)
    with pytest.raises(ValueError):
        J.save_note("not a day", "QQQ", "x")
    with pytest.raises(ValueError):
        J.save_note("2026-12-02", "../../etc", "x", path=path)


def test_pages_and_api(monkeypatch, tmp_path):
    from tests.test_app import get
    from quantlab import app
    monkeypatch.setattr(J, "notes_path", lambda: tmp_path / "notes.json")
    monkeypatch.setattr(J, "trades_path", lambda: tmp_path / "trades.csv")
    monkeypatch.setattr(J, "fetch_real", lambda days=3650: (J.read_saved(), False, "no MT5 here"))
    monkeypatch.setattr(J, "load_day_bars", lambda ticker, day: day_bars(day))
    s = app.make_server(port=0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s.server_address[1]}"
    try:
        code, html = get(base + "/journal")
        assert code == 200 and "Journal &amp; day replay" in html and "LightweightCharts" in html
        code, html = get(base + "/learn")
        assert code == 200 and "Edge or luck?" in html
        code, body = get(base + "/api/journal")
        assert code == 200 and json.loads(body)["connected"] is False
        code, body = get(base + "/api/journal/day?ticker=US100.cash&day=2026-12-01")
        p = json.loads(body)
        assert code == 200 and p["backtest"]["side"] == "long" and p["verdict"]["key"] == "backtest_only"
        assert get(base + "/api/journal/day?ticker=US100.cash")[0] == 400
        req = urllib.request.Request(base + "/api/journal/note", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"day": "2026-12-01", "symbol": "US100.cash", "text": "ok",
                                                      "tags": ["lesson"]}).encode())
        with urllib.request.urlopen(req) as r:
            assert json.loads(r.read())["note"]["tags"] == ["lesson"]
        assert json.loads(get(base + "/api/journal")[1])["entries"][0]["note"] == "ok"
    finally:
        s.shutdown(); s.server_close()
