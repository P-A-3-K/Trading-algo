"""QuantLab Live on the phone: the same dashboard, served by the live feed on the trading server.

Open  https://<server>.<tailnet>.ts.net/app  (or http://...:8765/app) on the phone while Tailscale is on,
log in ONCE with the feed's key (remembered in a cookie), then Chrome's menu -> "Add to Home screen".
Over HTTPS (tailscale serve) it opens full screen like an app; over plain http it opens as a browser tab.
This module holds the phone-only parts: login page, cookie check, web-app manifest, icons, service worker.
"""
import hashlib
import hmac
import struct
import zlib
from functools import lru_cache
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
COOKIE = "ql_live"
COOKIE_DAYS = 180
BG = (13, 17, 23)


def session_value(token: str) -> str:
    """The cookie's value: derived from the key, so a new key logs every phone out."""
    return hmac.new(token.encode("utf-8"), b"quantlab-live-phone", hashlib.sha256).hexdigest()


def cookie_ok(cookie_header: str, token: str) -> bool:
    for part in (cookie_header or "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == COOKIE:
            return hmac.compare_digest(value, session_value(token))
    return False


def set_cookie(token: str, secure: bool = False) -> str:
    return (f"{COOKIE}={session_value(token)}; Path=/; Max-Age={COOKIE_DAYS * 86400}; HttpOnly; SameSite=Strict"
            + ("; Secure" if secure else ""))


def clear_cookie() -> str:
    return f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"


def page_html() -> bytes:
    """The dashboard (web/live.html) pointed at the phone's data address, with the web-app bits."""
    html = (WEB / "live.html").read_text(encoding="utf-8")
    head = ('<link rel="manifest" href="/app/manifest.json">\n<meta name="theme-color" content="#0d1117">\n'
            '<meta name="mobile-web-app-capable" content="yes">\n<link rel="icon" href="/app/icon-192.png">\n'
            '<link rel="apple-touch-icon" href="/app/icon-192.png">\n</head>')
    html = html.replace("</head>", head, 1)
    boot = ('<script>window.QL_DATA_URL = "/app/data";\n'
            'if ("serviceWorker" in navigator) navigator.serviceWorker.register("/app/sw.js", { scope: "/app" })'
            '.catch(() => {});</script>\n<script src="/vendor/')
    return html.replace('<script src="/vendor/', boot, 1).encode("utf-8")


def login_html(error: str = "") -> bytes:
    msg = f'<p class="err">{error}</p>' if error else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QuantLab Live</title>
<link rel="manifest" href="/app/manifest.json"><meta name="theme-color" content="#0d1117">
<style>
body {{ margin: 0; background: #0d1117; color: #d6dde6; font: 15px/1.45 "Segoe UI", system-ui, sans-serif;
       min-height: 100vh; display: grid; place-items: center; }}
form {{ box-sizing: border-box; background: #161b22; border: 1px solid #2a3140; border-radius: 12px; padding: 22px; width: min(92vw, 380px); }}
h1 {{ margin: 0 0 4px; font-size: 20px; }} p {{ color: #8b95a5; margin: 0 0 16px; font-size: 13.5px; }}
input {{ width: 100%; box-sizing: border-box; padding: 11px 12px; border-radius: 8px; border: 1px solid #2a3140;
        background: #0d1117; color: #d6dde6; font: 15px ui-monospace, Consolas, monospace; }}
button {{ margin-top: 12px; width: 100%; padding: 11px; border: 0; border-radius: 8px; background: #26a69a;
         color: #fff; font: 600 15px "Segoe UI", system-ui, sans-serif; }}
.err {{ color: #ef5350; }}
</style></head><body>
<form method="post" action="/app/login">
<h1>QuantLab Live</h1>
<p>Enter the feed's key once (on the server: data\\live\\feed_token.txt). This phone remembers it.</p>
{msg}<input name="key" type="password" autocomplete="current-password" placeholder="key" required autofocus>
<button type="submit">Log in</button>
</form></body></html>""".encode("utf-8")


MANIFEST = {
    "name": "QuantLab Live", "short_name": "QuantLab", "start_url": "/app", "scope": "/app",
    "display": "standalone", "background_color": "#0d1117", "theme_color": "#0d1117", "orientation": "portrait",
    "icons": [{"src": "/app/icon-192.png", "sizes": "192x192", "type": "image/png"},
              {"src": "/app/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
}

# A pass-through service worker: no caching (the data must always be live); Chrome likes one for installing.
SERVICE_WORKER = b"self.addEventListener('install', e => self.skipWaiting());\n" \
                 b"self.addEventListener('activate', e => self.clients.claim());\n" \
                 b"self.addEventListener('fetch', () => {});\n"


@lru_cache(maxsize=4)
def icon_png(size: int) -> bytes:
    """Three candles (green, red, green) on the dark background, as a PNG (no image library needed)."""
    img = [[BG] * size for _ in range(size)]
    s = size / 192

    def rect(x0, y0, x1, y1, color):
        for y in range(max(0, int(y0 * s)), min(size, int(y1 * s))):
            row = img[y]
            for x in range(max(0, int(x0 * s)), min(size, int(x1 * s))):
                row[x] = color
    up, down = (38, 166, 154), (239, 83, 80)
    for cx, body, wick, color in ((52, (88, 140), (68, 156), up), (96, (70, 118), (52, 132), down),
                                  (140, (46, 104), (30, 120), up)):
        rect(cx - 3, wick[0], cx + 3, wick[1], color)
        rect(cx - 15, body[0], cx + 15, body[1], color)
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in img)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
