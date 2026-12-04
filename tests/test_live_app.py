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
    assert status("15:59", position={"side": "short", "profit": -144.0}) == "alert"   # not closed at 15:58
    assert status("11:00", sess=None, position={"side": "short", "profit": -144.0}) == "alert"   # weekend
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


def _req(url, data=None, cookie=None, token=None):
    headers = {}
    if cookie:
        headers["Cookie"] = cookie
    if token:
        headers["X-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers)

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    try:
        r = opener.open(req, timeout=5)
        return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_phone_login_cookie_and_app_files():
    from quantlab import live_phone as P
    httpd = LF.serve("127.0.0.1", 0, source=lambda: {"connected": True, "x": 2}, token="secret", record=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, _, body = _req(base + "/app")
        assert code == 200 and b"Log in" in body                            # not logged in: the login page
        assert _req(base + "/app/data")[0] == 401
        assert _req(base + "/app/login", data=b"key=nope")[0] == 401        # wrong key
        code, headers, _ = _req(base + "/app/login", data=b"key=secret")
        assert code == 303 and headers["Location"] == "/app"
        cookie = headers["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in headers["Set-Cookie"] and "secret" not in cookie  # the key itself is never stored
        code, _, body = _req(base + "/app", cookie=cookie)
        assert code == 200 and b'window.QL_DATA_URL = "/app/data"' in body and b"manifest.json" in body
        assert json.loads(_req(base + "/app/data", cookie=cookie)[2]) == {"connected": True, "x": 2}
        assert _req(base + "/app/data", cookie=P.COOKIE + "=" + P.session_value("other key"))[0] == 401
        m = json.loads(_req(base + "/app/manifest.json")[2])
        assert m["display"] == "standalone" and m["start_url"] == "/app"
        for size in (192, 512):
            png = _req(base + f"/app/icon-{size}.png")[2]
            assert png[:8] == b"\x89PNG\r\n\x1a\n" and int.from_bytes(png[16:20], "big") == size
        assert _req(base + "/app/sw.js")[0] == 200
        assert _req(base + "/vendor/lightweight-charts.standalone.production.js")[0] == 200
        assert _req(base + "/vendor/../live_feed.py")[0] == 404
        assert "Max-Age=0" in _req(base + "/app/logout", cookie=cookie)[1]["Set-Cookie"]
        assert _req(base + "/api/live", token="secret")[0] == 200            # the desktop app still works
    finally:
        httpd.shutdown()
