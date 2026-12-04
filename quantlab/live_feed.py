"""Live feed: a small READ-ONLY data service on the trading server, for the QuantLab Live app.

    python -m quantlab.live_feed                           # on the server; with  tailscale serve --bg 8765
    python -m quantlab.live_feed --host 100.x.y.z          # or straight on the Tailscale address (plain http)

The MetaTrader5 Python package only talks to an MT5 terminal on the SAME computer, so this runs
next to the robots and answers the app (on your home PC) over the network:
  GET /app        -> the phone app (log in once with the key, then a cookie; see live_phone.py)
  GET /api/live   -> one JSON snapshot: account, FTMO limits, balance curve + equity samples,
                     the 3 robot charts (today's 5-minute candles, opening range, pending orders,
                     open position with SL / TP, today's trades), robot status per market,
                     calendar (session times, next FOMC, holidays), costs, shadow filter.
Every request must carry the secret key (header X-Token). The key is made on the first run and
saved in data/live/feed_token.txt (git-ignored); copy it to the app once (python -m quantlab.live_app
setup ...). Nothing here sends, changes or closes orders.
Bind it to a PRIVATE address (Tailscale: 100.x.y.z), never to the open internet. The default host
127.0.0.1 only answers on the server itself.
Also records the account's equity once a minute to data/live/equity_log.csv (the intraday curve).
"""
import csv
import hmac
import json
import secrets
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from . import download as dl
from . import fills as F
from . import robots as R

SYMBOLS = ["GER40.cash", "US100.cash", "XAUUSD"]
RANGE_MIN = 60
CUTOFF_BEFORE_CLOSE = 120          # the EA's LastEntryMinutesBeforeClose
FLAT_BEFORE_CLOSE = 2              # the EA's CloseMinutesBefore
CANDLES = 220                      # 5-minute candles per chart (~18 hours)
ORDER_BUY_STOP, ORDER_SELL_STOP = 4, 5
DEFAULT_PORT = 8765


def token_path():
    return dl.DATA_DIR / "live" / "feed_token.txt"


def equity_log_path():
    return dl.DATA_DIR / "live" / "equity_log.csv"


def get_token() -> str:
    p = token_path()
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    p.parent.mkdir(parents=True, exist_ok=True)
    t = secrets.token_urlsafe(24)
    p.write_text(t, encoding="utf-8")
    return t


# ---------------------------------------------------------------- calendar and robot status
def session(day, cal=None):
    """(open, close) of the US cash session on `day` as UTC Timestamps, or None (weekend / holiday)."""
    import pandas_market_calendars as pmc
    cal = cal or pmc.get_calendar("XNYS")
    s = cal.schedule(str(day), str(day))
    if s.empty:
        return None
    return s["market_open"].iloc[0].tz_convert("UTC"), s["market_close"].iloc[0].tz_convert("UTC")


def fomc_days() -> set:
    from . import events
    try:
        ev = events.load()
        return {d.date() for d in ev.loc[ev.event == "FOMC", "date"]}
    except Exception:
        return set()


def calendar(now: pd.Timestamp, fomc: set = None, cal=None) -> dict:
    """Today's (or the next) session times as epochs, and the next FOMC / closed days."""
    import pandas_market_calendars as pmc
    cal = cal or pmc.get_calendar("XNYS")
    fomc = fomc if fomc is not None else fomc_days()
    ny = now.tz_convert(R.NEW_YORK)
    sched = cal.schedule(str(ny.date()), str((ny + pd.Timedelta(days=30)).date()))
    today = ny.date()
    nxt = None
    for d, row in sched.iterrows():
        close = row["market_close"].tz_convert("UTC")
        if d.date() > today or close > now:
            nxt = (d.date(), row["market_open"].tz_convert("UTC"), close)
            break
    weekdays = pd.bdate_range(ny.normalize().tz_localize(None), periods=22)
    open_days = set(sched.index.date)
    closed = [str(d.date()) for d in weekdays if d.date() not in open_days][:5]
    upcoming_fomc = sorted(d for d in fomc if d >= today)
    out = {"today_open": today in open_days, "fomc_today": today in fomc,
           "next_fomc": str(upcoming_fomc[0]) if upcoming_fomc else None, "closed_days": closed}
    if nxt:
        d, o, c = nxt
        ep = lambda t: int(t.timestamp())
        out.update({"session_day": str(d), "open": ep(o), "range_end": ep(o + pd.Timedelta(minutes=RANGE_MIN)),
                    "cutoff": ep(c - pd.Timedelta(minutes=CUTOFF_BEFORE_CLOSE)),
                    "flatten": ep(c - pd.Timedelta(minutes=FLAT_BEFORE_CLOSE)), "close": ep(c),
                    "early_close": c.tz_convert(R.NEW_YORK).hour < 16, "fomc_session": d in fomc})
    return out


def robot_status(now: pd.Timestamp, sess, fomc_today: bool, orders: list, position, trades_today: list) -> dict:
    """What the robot on one chart should be doing right now, from the clock and the account."""
    def st(key, text, level="info"):
        return {"key": key, "text": text, "level": level}
    if position:
        late = sess is None or now >= sess[1] - pd.Timedelta(minutes=FLAT_BEFORE_CLOSE)
        if late:                                     # the robot should have closed it: something failed
            return st("alert", f"STILL OPEN after the close ({position['side']}, {position['profit']:+,.2f}): "
                               f"check MT5", "bad")
        return st("in_trade", f"In a {position['side']} trade: {position['profit']:+,.2f}", "live")
    if trades_today:
        pl = sum(t.get("profit") or 0 for t in trades_today)
        return st("done", f"Done for today: {pl:+,.2f}", "good" if pl >= 0 else "bad")
    if sess is None:
        return st("closed", "Market closed today (weekend / holiday)")
    o, c = sess
    if fomc_today:
        return st("fomc", "FOMC decision day: skipped")
    if now < o:
        return st("waiting", "Waiting for the open")
    if now < o + pd.Timedelta(minutes=RANGE_MIN):
        return st("range", "Building the opening range")
    if now >= c - pd.Timedelta(minutes=FLAT_BEFORE_CLOSE):
        return st("done", "Done for today: no breakout")
    if orders:
        return st("orders", "Orders out: waiting for a breakout", "live")
    if now >= c - pd.Timedelta(minutes=CUTOFF_BEFORE_CLOSE):
        return st("done", "No breakout before the 14:00 cut-off")
    return st("alert", "No orders and no trade: is the robot running?", "bad")


def opening_range(candles: list, sess) -> dict:
    """High / low of the candles inside the first hour of today's session (None until complete)."""
    if not sess or not candles:
        return None
    o = int(sess[0].timestamp())
    end = o + RANGE_MIN * 60
    inside = [c for c in candles if o <= c["time"] < end]
    if not inside:
        return None
    complete = inside[-1]["time"] + 300 >= end
    return {"high": max(c["high"] for c in inside), "low": min(c["low"] for c in inside),
            "from": o, "to": end, "complete": complete}


# ---------------------------------------------------------------- the snapshot
def charts(mt5, now, sess, fomc_today, positions, trades, offset=R.SERVER_MINUS_NY) -> list:
    pending = [o for o in (mt5.orders_get() or ()) if F.is_ours(o.magic)]
    out = []
    midnight_ny = now.tz_convert(R.NEW_YORK).normalize().tz_convert("UTC")
    for sym in SYMBOLS:
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, CANDLES)
        candles = []
        if rates is not None and len(rates):
            t = R.server_to_utc(np.asarray(rates["time"], dtype="int64"), offset)
            candles = [{"time": int(ts.timestamp()), "open": float(r["open"]), "high": float(r["high"]),
                        "low": float(r["low"]), "close": float(r["close"])} for ts, r in zip(t, rates)]
        orders = [{"side": "buy stop" if o.type == ORDER_BUY_STOP else "sell stop", "price": float(o.price_open),
                   "sl": float(o.sl) or None, "tp": float(o.tp) or None, "volume": float(o.volume_current)}
                  for o in pending if o.symbol == sym and o.type in (ORDER_BUY_STOP, ORDER_SELL_STOP)]
        pos = next((p for p in positions if p["symbol"] == sym), None)
        today = [t for t in trades if t["symbol"] == sym and t["opened"] >= int(midnight_ny.timestamp())]
        out.append({"symbol": sym, "candles": candles, "range": opening_range(candles, sess), "orders": orders,
                    "position": pos, "trades": today,
                    "status": robot_status(now, sess, fomc_today, orders, pos, today)})
    return out


def trading_days(deals, offset=R.SERVER_MINUS_NY) -> int:
    """FTMO's 'trading days': Prague days with at least one opened trade."""
    opens = [d for d in deals if d.type in (0, 1) and getattr(d, "entry", 0) == 0]
    if not opens:
        return 0
    t = R.server_to_utc([d.time for d in opens], offset).tz_convert(R.PRAGUE)
    return len(set(t.date))


def equity_samples(days: int = 5) -> list:
    p = equity_log_path()
    if not p.exists():
        return []
    cut = time.time() - days * 86400
    out = []
    with p.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            try:
                t, eq = int(row[0]), float(row[1])
            except (ValueError, IndexError):
                continue
            if t >= cut:
                out.append({"t": t, "equity": eq})
    return out


def collect(start=None, target: float = 0.10, min_days: int = 4) -> dict:
    """The whole snapshot from the MT5 terminal on this computer (read-only)."""
    from . import mt5 as M
    now = pd.Timestamp.now(tz="UTC")
    with R._LOCK:
        try:
            mt5, _ = M.connect()
        except Exception as e:
            return {"connected": False, "reason": str(e), "now": int(now.timestamp())}
        acc = mt5.account_info()
        nowdt = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(datetime(2015, 1, 1), nowdt + timedelta(days=1)) or ()
        orders = mt5.history_orders_get(nowdt - timedelta(days=92), nowdt + timedelta(days=1)) or ()
        positions = mt5.positions_get() or ()
        halves = {s: F.half_spread_bps(s, mt5) for s in {d.symbol for d in deals if d.symbol}}
        snap = R.build(acc, deals, orders, positions, start=start, half_spreads=halves,
                       notional=lambda s, v, p: F.notional(mt5, s, v, p), shadow_log=R.read_shadow_log())
        cal = calendar(now)
        sess = session(now.tz_convert(R.NEW_YORK).date())
        snap["charts"] = charts(mt5, now, sess, cal["fomc_today"], snap["positions"], snap["trades"])
        snap["objectives"] = {"target_pct": target * 100, "trading_days": trading_days(deals), "min_days": min_days}
    snap["calendar"] = cal
    snap["equity_samples"] = equity_samples()
    snap["now"] = int(now.timestamp())
    return snap


def record_equity_forever(every: int = 60):
    """Background: append (time, equity, balance) once a minute."""
    from . import mt5 as M
    p = equity_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            with R._LOCK:
                mt5, _ = M.connect()
                a = mt5.account_info()
            with p.open("a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow([int(time.time()), round(float(a.equity), 2), round(float(a.balance), 2)])
        except Exception:
            pass
        time.sleep(every)


# ---------------------------------------------------------------- the HTTP service
class Feed:
    def __init__(self, source, token: str, cache_seconds: float = 2.0):
        self.source, self.token, self.cache_seconds = source, token, cache_seconds
        self._cache, self._at, self._lock = None, 0.0, threading.Lock()

    def live(self) -> dict:
        with self._lock:
            if self._cache is None or time.time() - self._at > self.cache_seconds:
                self._cache, self._at = self.source(), time.time()
            return self._cache


def make_handler(feed: Feed):
    from . import live_phone as P

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def raw(self, code: int, body: bytes, ctype: str, headers: dict = None, cache: bool = False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def send(self, code: int, obj):
            self.raw(code, json.dumps(obj, default=_json).encode("utf-8"), "application/json")

        def key_ok(self) -> bool:
            return hmac.compare_digest(self.headers.get("X-Token", ""), feed.token)

        def phone_ok(self) -> bool:
            return P.cookie_ok(self.headers.get("Cookie", ""), feed.token)

        def data(self):
            try:
                return self.send(200, feed.live())
            except Exception as e:                           # never crash the service
                return self.send(500, {"error": str(e)})

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/") or "/"
            if path == "/api/live":                          # the desktop app (key in a header)
                return self.data() if self.key_ok() else self.send(401, {"error": "wrong or missing key"})
            # ---- the phone app (key once, then a cookie)
            if path in ("/", "/app"):
                if not self.phone_ok():
                    return self.raw(200, P.login_html(), "text/html; charset=utf-8")
                return self.raw(200, P.page_html(), "text/html; charset=utf-8")
            if path == "/app/data":
                return self.data() if (self.phone_ok() or self.key_ok()) else self.send(401, {"error": "log in again"})
            if path == "/app/logout":
                return self.raw(303, b"", "text/plain", {"Location": "/app", "Set-Cookie": P.clear_cookie()})
            if path == "/app/manifest.json":
                return self.raw(200, json.dumps(P.MANIFEST).encode("utf-8"), "application/manifest+json", cache=True)
            if path == "/app/sw.js":
                return self.raw(200, P.SERVICE_WORKER, "text/javascript", {"Service-Worker-Allowed": "/app"})
            if path in ("/app/icon-192.png", "/app/icon-512.png"):
                return self.raw(200, P.icon_png(192 if "192" in path else 512), "image/png", cache=True)
            if path.startswith("/vendor/"):
                f = P.WEB / "vendor" / Path(path).name
                if f.suffix == ".js" and f.exists():
                    return self.raw(200, f.read_bytes(), "text/javascript", cache=True)
            return self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?")[0].rstrip("/") != "/app/login":
                return self.send(404, {"error": "not found"})
            n = min(int(self.headers.get("Content-Length") or 0), 4096)
            key = parse_qs(self.rfile.read(n).decode("utf-8", "replace")).get("key", [""])[0].strip()
            if not hmac.compare_digest(key, feed.token):
                time.sleep(1.0)                              # slows down guessing
                return self.raw(401, P.login_html("Wrong key."), "text/html; charset=utf-8")
            secure = self.headers.get("X-Forwarded-Proto", "") == "https"
            return self.raw(303, b"", "text/plain", {"Location": "/app", "Set-Cookie": P.set_cookie(feed.token, secure)})
    return Handler


def _json(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if v != v else float(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return int(v.timestamp())
    return str(v)


def serve(host: str, port: int, source=None, token: str = None, record: bool = True):
    token = token or get_token()
    feed = Feed(source or collect, token)
    httpd = ThreadingHTTPServer((host, port), make_handler(feed))
    if record:
        threading.Thread(target=record_equity_forever, daemon=True).start()
    return httpd


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    host = args[args.index("--host") + 1] if "--host" in args else "127.0.0.1"
    port = int(args[args.index("--port") + 1]) if "--port" in args else DEFAULT_PORT
    start = float(args[args.index("--start") + 1]) if "--start" in args else None
    token = get_token()
    httpd = serve(host, port, source=lambda: collect(start))
    print(f"QuantLab live feed (read-only) on http://{host}:{port}")
    print(f"Key (keep it private, don't paste it anywhere else): {token}")
    if host in ("127.0.0.1", "localhost"):
        print("  Published by 'tailscale serve' as https://<this server>.<tailnet>.ts.net  (see the Tailscale menu)")
        print("  PC:     .venv\\Scripts\\python -m quantlab.live_app setup https://<server>.<tailnet>.ts.net <key>")
        print("  Phone:  open https://<server>.<tailnet>.ts.net/app , log in with the key, Add to Home screen")
    else:
        print(f"  PC:     .venv\\Scripts\\python -m quantlab.live_app setup http://{host}:{port} <key>")
        print(f"  Phone:  open http://{host}:{port}/app")
    if host in ("0.0.0.0", "::"):
        print("  WARNING: listening on every network address. Use the server's Tailscale address instead.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
