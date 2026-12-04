"""QuantLab Live app: the server feed (robot status, range, calendar, key check) and the app's helper."""
import json
import threading
import urllib.request

import pandas as pd
import pytest

from quantlab import live_app as A
from quantlab import live_feed as LF

NY = "America/New_York"


def at(hhmm, day="2026-12-04"):
    return pd.Timestamp(f"{day} {hhmm}", tz=NY).tz_convert("UTC")


SESS = (at("09:30"), at("16:00"))


def status(hhmm, **kw):
    args = dict(fomc_today=False, orders=[], position=None, trades_today=[])
    args.update(kw)
    return LF.robot_status(at(hhmm), args.pop("sess", SESS), args["fomc_today"], args["orders"], args["position"],
                           args["trades_today"])["key"]


def test_robot_status_through_the_day():
    assert status("08:00") == "waiting"
    assert status("10:00") == "range"
    assert status("11:00", orders=[{"side": "buy stop"}]) == "orders"
    assert status("11:00") == "alert"                                  # no orders, no trade: robot down?
    assert status("12:00", position={"side": "long", "profit": 12.0}) == "in_trade"
    assert status("13:00", trades_today=[{"profit": -50.0}]) == "done"
    assert status("14:30") == "done"                                   # after the 14:00 cut-off: nothing to do
    assert status("15:59") == "done"
    assert status("11:00", fomc_today=True) == "fomc"
    assert status("11:00", sess=None) == "closed"


def test_opening_range_uses_the_first_hour():
    o = int(SESS[0].timestamp())
    candles = [{"time": o + i * 300, "high": 100 + i, "low": 90 - i, "open": 95, "close": 95} for i in range(20)]
    r = LF.opening_range(candles, SESS)
    assert r["high"] == 111 and r["low"] == 79 and r["complete"]        # 12 candles: 9:30 ... 10:25
    assert not LF.opening_range(candles[:5], SESS)["complete"]
    assert LF.opening_range(candles, None) is None


def test_calendar_times_and_holidays():
    c = LF.calendar(at("11:00"), fomc={pd.Timestamp("2026-12-09").date()})
    assert c["session_day"] == "2026-12-04" and c["open"] == int(at("09:30").timestamp())
    assert c["cutoff"] == int(at("14:00").timestamp()) and c["flatten"] == int(at("15:58").timestamp())
    assert c["next_fomc"] == "2026-12-09" and not c["fomc_today"]
    assert "2026-12-25" in c["closed_days"]
    early = LF.calendar(at("10:00", "2026-11-27"), fomc=set())         # day after Thanksgiving: 13:00 close
    assert early["early_close"] and early["cutoff"] == int(at("11:00", "2026-11-27").timestamp())
    weekend = LF.calendar(at("10:00", "2026-12-05"), fomc=set())
    assert weekend["session_day"] == "2026-12-07" and not weekend["today_open"]


def get(url, token=None):
    req = urllib.request.Request(url, headers={"X-Token": token} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_feed_requires_the_key():
    httpd = LF.serve("127.0.0.1", 0, source=lambda: {"connected": True, "x": 1}, token="secret", record=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/api/live"
    try:
        assert get(url)[0] == 401 and get(url, "wrong")[0] == 401
        assert get(url, "secret") == (200, {"connected": True, "x": 1})
        assert get(url.replace("/api/live", "/other"), "secret")[0] == 404
    finally:
        httpd.shutdown()


def test_app_helper_serves_page_and_data(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "config_path", lambda: tmp_path / "app.json")
    assert "Not set up" in A.fetch_remote(A.load_config())["reason"]
    A.save_config("http://127.0.0.1:9/", "k")                           # nothing listens on port 9
    assert A.load_config() == {"url": "http://127.0.0.1:9", "token": "k"}
    assert "not reachable" in A.fetch_remote(A.load_config(), timeout=1)["reason"]
    httpd = A.start_helper(A.sample)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "QuantLab Live" in page and "/vendor/lightweight-charts" in page
        assert urllib.request.urlopen(base + "/vendor/lightweight-charts.standalone.production.js").status == 200
        d = get(base + "/api/live")[1]
        assert d["connected"] and d["demo"] and len(d["charts"]) == 3
        assert {c["status"]["key"] for c in d["charts"]} == {"done", "in_trade", "orders"}
    finally:
        httpd.shutdown()
