"""QuantLab Live: a desktop app with everything about the FTMO account and the 3 robots.

    python -m quantlab.live_app setup http://100.x.y.z:8765 <key>   # once: where the server's feed is
    python -m quantlab.live_app                                     # open the app window
    python -m quantlab.live_app --demo                              # made-up data (no server needed)
    python -m quantlab.live_app --browser                           # in the web browser instead

The data comes from the trading SERVER (python -m quantlab.live_feed runs there next to MT5 and the
robots); this PC only displays it. A small helper on this PC (127.0.0.1 only) fetches the feed with
the secret key and hands it to the window, so the key never sits in the page. Read-only.
Settings: data/live/app.json (git-ignored). The window needs pywebview:
    .venv\\Scripts\\python -m pip install pywebview
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from . import download as dl

WEB = Path(__file__).resolve().parent / "web"
TITLE = "QuantLab Live"


def config_path():
    return dl.DATA_DIR / "live" / "app.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_config(url: str, token: str):
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text(json.dumps({"url": url.rstrip("/"), "token": token}, indent=1), encoding="utf-8")


def fetch_remote(cfg: dict, timeout: float = 6.0) -> dict:
    import requests
    if not cfg.get("url") or not cfg.get("token"):
        return {"connected": False, "reason": "Not set up: python -m quantlab.live_app setup <url> <key>"}
    try:
        r = requests.get(cfg["url"] + "/api/live", headers={"X-Token": cfg["token"]}, timeout=timeout)
    except requests.RequestException as e:
        return {"connected": False, "reason": f"Server not reachable ({type(e).__name__}). Is Tailscale on and the "
                                              f"feed running on the server?"}
    if r.status_code == 401:
        return {"connected": False, "reason": "The server refused the key: run setup again with the key it prints."}
    if r.status_code != 200:
        return {"connected": False, "reason": f"Server error {r.status_code}: {r.text[:200]}"}
    return r.json()


# ---------------------------------------------------------------- demo data (no server)
def sample(now: pd.Timestamp = None, seed: int = 3) -> dict:
    """A realistic made-up snapshot: mid-afternoon, one trade done, one open, one with orders out."""
    from . import live_feed as LF
    real = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    ny = real.tz_convert("America/New_York").normalize()
    if ny.weekday() >= 5:                                         # weekend: show the last Friday
        ny -= pd.Timedelta(days=ny.weekday() - 4)
    o = (ny + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")
    now = o + pd.Timedelta(hours=3, minutes=10)                   # always early afternoon (12:40 New York)
    rng = np.random.default_rng(seed)
    start = 100_000.0
    ep = lambda t: int(pd.Timestamp(t).timestamp())
    charts = []
    plan = [("GER40.cash", 24_610.0, "done", 1), ("US100.cash", 25_380.0, "in", -1), ("XAUUSD", 4_015.0, "orders", 0)]
    trades = []
    positions = []
    for sym, px, state, side in plan:
        t0 = o - pd.Timedelta(hours=14)
        times = pd.date_range(t0, now.floor("5min"), freq="5min")
        steps = rng.normal(0, px * 0.0006, len(times))
        close = px + np.cumsum(steps)
        k = int((o + pd.Timedelta(minutes=60) - t0) / pd.Timedelta("5min"))
        drift = np.zeros(len(times))
        drift[k:] = np.linspace(0, side * px * 0.004, len(times) - k)
        close = close + drift
        op = np.r_[close[0], close[:-1]]
        hi = np.maximum(op, close) + abs(rng.normal(0, px * 0.0003, len(times)))
        lo = np.minimum(op, close) - abs(rng.normal(0, px * 0.0003, len(times)))
        candles = [{"time": ep(t), "open": round(a, 2), "high": round(b, 2), "low": round(c, 2), "close": round(d, 2)}
                   for t, a, b, c, d in zip(times, op, hi, lo, close)]
        sess = (o, o + pd.Timedelta(hours=6, minutes=30))
        rg = LF.opening_range(candles, sess)
        orders, pos, today = [], None, []
        risk = rg["high"] - rg["low"]
        if state == "orders":
            orders = [{"side": "buy stop", "price": rg["high"], "sl": rg["low"], "tp": rg["high"] + risk, "volume": 1.2},
                      {"side": "sell stop", "price": rg["low"], "sl": rg["high"], "tp": rg["low"] - risk, "volume": 1.2}]
        elif state == "in":
            entry = rg["low"]
            pos = {"symbol": sym, "side": "short", "volume": 2.0, "open": entry, "now": candles[-1]["close"],
                   "sl": rg["high"], "tp": entry - risk, "profit": round((entry - candles[-1]["close"]) * 2.0, 2),
                   "opened": ep(o + pd.Timedelta(minutes=85))}
            positions.append(pos)
        else:
            entry, ex = rg["high"], rg["high"] + risk
            today = [{"symbol": sym, "side": "long", "entry by": "stop", "entry slip bp": 0.1, "exit by": "take profit",
                      "exit slip bp": 0.0, "result bp": round(risk / entry * 1e4, 2), "profit": 612.4,
                      "opened": ep(o + pd.Timedelta(minutes=70)), "closed": ep(o + pd.Timedelta(minutes=150))}]
            trades += today
        charts.append({"symbol": sym, "candles": candles, "range": rg, "orders": orders, "position": pos,
                       "trades": today, "status": LF.robot_status(now, sess, False, orders, pos, today)})
    hist = pd.date_range(now - pd.Timedelta(days=20), now, freq="1D")
    bal = start + np.cumsum(rng.normal(120, 450, len(hist)))
    curve = [{"t": ep(t), "balance": round(b, 2)} for t, b in zip(hist, bal)]
    equity = float(bal[-1]) + sum(p["profit"] for p in positions)
    curve[-1]["equity"] = round(equity, 2)
    samples = [{"t": ep(t), "equity": round(float(bal[-1]) + v, 2)} for t, v in
               zip(pd.date_range(now - pd.Timedelta(hours=8), now, freq="1min"), np.cumsum(rng.normal(0, 25, 481)))]
    day_balance = float(bal[-2])
    from . import robots as R
    trades += [{"symbol": s, "side": sd, "entry by": "stop", "entry slip bp": sl, "exit by": ex, "exit slip bp": es,
                "result bp": rb, "profit": pr, "opened": ep(now - pd.Timedelta(days=d, hours=4)),
                "closed": ep(now - pd.Timedelta(days=d, hours=2))}
               for s, sd, sl, ex, es, rb, pr, d in [("XAUUSD", "short", 0.3, "stop loss", 0.4, -38.5, -410.2, 1),
                                                    ("US100.cash", "long", -0.2, "take profit", 0.0, 41.0, 520.0, 1),
                                                    ("GER40.cash", "short", 0.0, "end of day", 0.2, 12.3, 140.8, 2)]]
    return {"connected": True, "demo": True, "now": ep(now),
            "account": {"company": "FTMO (demo data)", "server": "FTMO-Demo", "currency": "USD", "demo": True,
                        "balance": float(bal[-1]), "equity": equity, "start": start, "day_balance": day_balance,
                        "today": equity - day_balance, "day_start": ep(now.normalize())},
            "limits": R.limits(start, float(bal[-1]), equity, day_balance), "positions": positions, "curve": curve,
            "equity_samples": samples, "trades": trades, "charts": charts,
            "objectives": {"target_pct": 10.0, "trading_days": 9, "min_days": 4},
            "verdict": R.cost_verdict(1.05, 23),
            "costs": [{"symbol": "GER40.cash", "trades": 8, "cost per trip bp": 0.71},
                      {"symbol": "US100.cash", "trades": 8, "cost per trip bp": 0.62},
                      {"symbol": "XAUUSD", "trades": 7, "cost per trip bp": 1.31}],
            "shadow": {"date": str(ny.date()), "latest": [{"market": "US100.cash", "side": "short", "probability": 0.51,
                                                            "verdict": "take"}], "compare": [], "paired": 0},
            "calendar": {"today_open": True, "fomc_today": False, "next_fomc": "2026-12-09", "closed_days": ["2026-12-25"],
                         "session_day": str(ny.date()), "open": ep(o), "range_end": ep(o + pd.Timedelta(minutes=60)),
                         "cutoff": ep(o + pd.Timedelta(hours=4, minutes=30)),
                         "flatten": ep(o + pd.Timedelta(hours=6, minutes=28)), "close": ep(o + pd.Timedelta(hours=6, minutes=30)),
                         "early_close": False, "fomc_session": False}}


# ---------------------------------------------------------------- the local helper + window
def make_handler(get_data):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, (WEB / "live.html").read_bytes(), "text/html; charset=utf-8")
            if path.startswith("/vendor/") and "/.." not in path:
                f = WEB / "vendor" / Path(path).name
                if f.exists():
                    return self._send(200, f.read_bytes(), "application/javascript")
            if path == "/api/live":
                from .live_feed import _json
                return self._send(200, json.dumps(get_data(), default=_json).encode("utf-8"), "application/json")
            return self._send(404, b"not found", "text/plain")
    return Handler


def start_helper(get_data, port: int = 0) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(get_data))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    if args and args[0] == "setup":
        if len(args) < 3:
            print("  Usage: python -m quantlab.live_app setup http://100.x.y.z:8765 <key>")
            return
        save_config(args[1], args[2])
        print(f"  Saved. Testing the connection to {args[1]} ...")
        d = fetch_remote(load_config())
        print("  OK: " + d["account"]["server"] if d.get("connected") else f"  Not connected yet: {d.get('reason')}")
        return
    demo = "--demo" in args
    get_data = sample if demo else (lambda: fetch_remote(load_config()))
    httpd = start_helper(get_data)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    if "--browser" not in args:
        try:
            import webview
        except ImportError:
            print("  pywebview is not installed (.venv\\Scripts\\python -m pip install pywebview): opening the browser.")
        else:
            webview.create_window(TITLE + (" (demo)" if demo else ""), url, width=1560, height=980,
                                  background_color="#0d1117", min_size=(1100, 700))
            webview.start()
            httpd.shutdown()
            return
    import webbrowser
    webbrowser.open(url)
    print(f"  {TITLE} at {url}  (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
