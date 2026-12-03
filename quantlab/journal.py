"""Trade journal and day replay: what the robot did on a day, next to what the rules say it should have done.

    python -m quantlab.journal                         # the robot's trades, newest first (MT5 open)
    python -m quantlab.journal US100.cash 2026-12-01   # one day as text: range, backtest trade, real trade

The web page is  /journal  in the app (start.bat). For one market and one New York day it shows:
  * the 5-minute candles of the day, replayed candle by candle (play / step), with the opening
    range (9:30-10:30 New York, the robots' 60-minute range) appearing once it is complete;
  * the BACKTEST's trade on those candles with the robots' settings (ORB 60m, target 1R, skip
    FOMC, flat at the close): entry, stop, target, exit and why;
  * the ROBOT's real trades that day (from MT5): price asked vs price got, exit reason;
  * a verdict: same trade / different / only one of them traded, with the differences in bp;
  * your note on that day (saved in data/journal/notes.json, never sent anywhere).
The robot's trades are cached in data/journal/trades.csv each time MT5 is reachable, so the page
still works later with the terminal closed. Read-only towards MT5: nothing here sends orders.

Candles: MT5 symbols (US100.cash, GER40.cash, XAUUSD) come from the saved MT5 history, refreshed
when the terminal is open; any other ticker (QQQ, EWG, GLD...) from the usual 5m data, so the
replay also works for learning on days the robots never traded.
"""
import json
import sys
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import download as dl
from . import fills as F

NEW_YORK = "America/New_York"
SERVER_MINUS_NY = 7
ROBOT_MARKETS = ("US100.cash", "GER40.cash", "XAUUSD")
# The settings the demo robots run with (mql5/QuantLabORB.mq5 inputs on the server, 2026-12-02)
ROBOT = {"session": "US", "range_minutes": 60, "rr": 1.0, "stop_at": "other side", "allow_short": True,
         "skip_fomc": True}
SHOW_FROM, SHOW_TO = 8 * 60, 16 * 60 + 30         # replay window on the New York clock
TAGS = ("as planned", "slippage", "news day", "robot error", "data gap", "lesson")
SAME_BP = 5.0                                     # entries / exits within this many bp count as "the same"
_LOCK = threading.Lock()                          # the MetaTrader5 package is not thread-safe
EPOCH = pd.Timestamp("1970-01-01")


def folder():
    return dl.DATA_DIR / "journal"


def notes_path():
    return folder() / "notes.json"


def trades_path():
    return folder() / "trades.csv"


def wall(t) -> int:
    """A time -> seconds on the New York wall clock (how the app's charts label intraday candles)."""
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return int((t.tz_convert(NEW_YORK).tz_localize(None) - EPOCH).total_seconds())


def key(day: str, symbol: str) -> str:
    return f"{day}|{symbol}"


# ---- Notes ------------------------------------------------------------------------------------

def load_notes(path=None) -> dict:
    p = path or notes_path()
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_note(day: str, symbol: str, text: str, tags=(), path=None) -> dict:
    """Save (or with empty text and no tags, delete) the note for one market-day."""
    pd.Timestamp(day)                                         # raises ValueError on a bad date
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    symbol = clean_symbol(symbol)
    text = str(text or "")[:5000]
    tags = [t for t in TAGS if t in set(tags or ())]
    p = path or notes_path()
    notes = load_notes(p)
    k = key(day, symbol)
    if text.strip() or tags:
        notes[k] = {"text": text, "tags": tags, "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    else:
        notes.pop(k, None)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(notes, f, indent=1, ensure_ascii=False)
    tmp.replace(p)
    return notes.get(k, {"text": "", "tags": []})


def clean_symbol(symbol: str) -> str:
    s = str(symbol or "").strip()
    if s.upper().startswith("MT5:"):
        s = s[4:]
    if not s or len(s) > 40 or any(c in s for c in "|/\\\n\r"):
        raise ValueError(f"Not a market name: {symbol!r}")
    return s


# ---- The robot's real trades ------------------------------------------------------------------

TRADE_COLS = ["symbol", "side", "volume", "opened", "closed", "entry by", "entry asked", "entry got", "exit by",
              "exit asked", "exit got", "entry slip bp", "exit slip bp", "result bp", "profit", "commission", "swap"]


def real_trips(orders, deals, offset: int = SERVER_MINUS_NY) -> pd.DataFrame:
    """Round trips of our robots with times in real UTC (MT5 gives the broker's clock)."""
    from .robots import server_to_utc
    trips = F.round_trips(orders or (), deals or ())
    if trips.empty:
        return pd.DataFrame(columns=TRADE_COLS)
    trips["opened"] = server_to_utc(trips["opened"], offset)
    trips["closed"] = server_to_utc(trips["closed"], offset)
    return trips[TRADE_COLS].sort_values("opened").reset_index(drop=True)


def merge_saved(new: pd.DataFrame, path=None) -> pd.DataFrame:
    """Add newly seen trades to the saved ones (MT5 history can be trimmed; the journal keeps them)."""
    p = path or trades_path()
    old = read_saved(p)
    both = pd.concat([old, new], ignore_index=True) if len(old) else new.copy()
    if both.empty:
        return both
    both["opened"] = pd.to_datetime(both["opened"], utc=True)
    both["closed"] = pd.to_datetime(both["closed"], utc=True)
    both = both.drop_duplicates(["symbol", "opened", "side"], keep="last").sort_values("opened").reset_index(drop=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = both.copy()
    for c in ("opened", "closed"):
        out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(p, index=False, encoding="utf-8")
    return both


def read_saved(path=None) -> pd.DataFrame:
    p = path or trades_path()
    try:
        df = pd.read_csv(p, encoding="utf-8")
    except (OSError, ValueError):
        return pd.DataFrame(columns=TRADE_COLS)
    df["opened"] = pd.to_datetime(df["opened"], utc=True)
    df["closed"] = pd.to_datetime(df["closed"], utc=True)
    return df


def fetch_real(days: int = 3650):
    """(trades, connected, reason): live from MT5 when it's open (and saved), else the saved copy."""
    from . import mt5 as M
    with _LOCK:
        try:
            mt5, _ = M.connect()
            now = datetime.now(timezone.utc)
            deals = mt5.history_deals_get(now - timedelta(days=days), now + timedelta(days=1)) or ()
            orders = mt5.history_orders_get(now - timedelta(days=days), now + timedelta(days=1)) or ()
        except Exception as e:
            return read_saved(), False, str(e)
    return merge_saved(real_trips(orders, deals)), True, ""


def ny_day(t) -> str:
    return pd.Timestamp(t).tz_convert(NEW_YORK).strftime("%Y-%m-%d")


def entries(trades: pd.DataFrame, notes: dict) -> list:
    """One journal line per (New York day, market) with a robot trade or a note, newest first."""
    rows = {}
    for _, r in trades.iterrows():
        k = key(ny_day(r["opened"]), r["symbol"])
        e = rows.setdefault(k, {"day": k.split("|")[0], "symbol": r["symbol"], "trades": 0, "profit": 0.0,
                                "result bp": 0.0, "sides": [], "exits": []})
        e["trades"] += 1
        e["profit"] += float(r["profit"] or 0) + float(r.get("commission", 0) or 0) + float(r.get("swap", 0) or 0)
        e["result bp"] += float(r["result bp"])
        e["sides"].append(r["side"])
        e["exits"].append(r["exit by"])
    for k, n in notes.items():
        day, sym = k.split("|", 1)
        rows.setdefault(k, {"day": day, "symbol": sym, "trades": 0, "profit": 0.0, "result bp": None,
                            "sides": [], "exits": []})
    out = []
    for k, e in rows.items():
        n = notes.get(k, {})
        out.append(e | {"profit": round(e["profit"], 2),
                        "result bp": None if e["result bp"] is None else round(e["result bp"], 2),
                        "note": n.get("text", ""), "tags": n.get("tags", [])})
    return sorted(out, key=lambda e: (e["day"], e["symbol"]), reverse=True)


# ---- Candles and the backtest's version of the day --------------------------------------------

def load_day_bars(ticker: str, day: str) -> pd.DataFrame:
    """5m candles of one New York day (refreshing the saved MT5 history when the terminal is open)."""
    t = str(ticker).strip()
    sym = t[4:] if t.upper().startswith("MT5:") else t
    if t.upper().startswith("MT5:") or sym in ROBOT_MARKETS:
        from . import mt5 as M
        try:
            with _LOCK:
                M.download(sym, "5m")
        except Exception:
            pass                                   # no terminal: use what's saved
        bars = dl.load_bars("MT5:" + sym, "5m", "all")
    else:
        bars = dl.load_bars(t, "5m", "all")
    return day_slice(bars, day)


def day_slice(bars: pd.DataFrame, day: str) -> pd.DataFrame:
    d = pd.Timestamp(day).date()
    local = bars.index.tz_convert(NEW_YORK)
    return bars[local.date == d]


def backtest_day(bars: pd.DataFrame, settings: dict = None):
    """Run the robots' ORB on one day's candles: (trade or None, range dict or None, FOMC flag)."""
    from . import strategies
    cls = strategies.get("OpeningRangeBreakout")
    orb = sys.modules[cls.__module__]
    SESSIONS, fomc_days = orb.SESSIONS, orb.fomc_days
    cfg = dict(ROBOT, **(settings or {}))
    strat = cls(**cfg)
    res = strat.run(bars)
    tz, open_m, _ = SESSIONS[cfg["session"]]
    local = bars.index.tz_convert(tz)
    minutes = local.hour * 60 + local.minute
    step = int(pd.Series(bars.index[1:] - bars.index[:-1]).median().total_seconds() // 60) if len(bars) > 1 else 5
    end = open_m + int(cfg["range_minutes"])
    in_range = (minutes >= open_m) & (minutes + step <= end)
    rng = None
    if in_range.any() and (minutes[in_range].max() + step == end):
        part = bars[in_range]
        hi, lo = float(part["high"].max()), float(part["low"].min())
        rng = {"high": hi, "low": lo, "start": wall(part.index[0]),
               "end": wall(part.index[-1] + pd.Timedelta(minutes=step)),
               "width bp": round((hi - lo) / ((hi + lo) / 2) * 1e4, 1),
               "high at": wall(part["high"].idxmax()), "low at": wall(part["low"].idxmin())}
    fomc = bool(len(bars)) and cfg["session"] == "US" and local[0].date() in fomc_days()
    trades = [t for t in (res.trades or [])]
    if not trades:
        return None, rng, fomc
    t = trades[0]
    risk = abs(t.entry_price - t.stop) if t.stop is not None else np.nan
    out = {"side": "long" if t.side > 0 else "short", "entry": float(t.entry_price), "entry at": wall(t.entry_date),
           "stop": None if t.stop is None else float(t.stop), "target": None if t.target is None else float(t.target),
           "exit": None if t.exit_price is None else float(t.exit_price),
           "exit at": None if t.exit_date is None else wall(t.exit_date), "exit by": t.exit_reason or "still open"}
    if t.exit_price is not None:
        out["result bp"] = round(t.side * (t.exit_price / t.entry_price - 1) * 1e4, 2)
        out["result R"] = round(t.side * (t.exit_price - t.entry_price) / risk, 2) if risk else None
    return out, rng, fomc


def day_events(day: str) -> list:
    """Scheduled news that day (FOMC, CPI, NFP) from the repo's events/ folder."""
    try:
        from .events import load
        ev = load()
        return sorted(set(ev.loc[ev["date"].dt.strftime("%Y-%m-%d") == day, "event"]))
    except Exception:
        return []


def compare(bt, real: list) -> dict:
    """Did the robot do what the rules say? Verdict + the differences in bp."""
    if bt is None and not real:
        return {"key": "none", "text": "Neither traded: no break of the range (or the day was skipped)."}
    if bt is None:
        return {"key": "robot_only", "text": "The robot traded but the backtest on these candles didn't. "
                "Look for a data gap, a different range (candles differ between feeds) or a robot restart."}
    if not real:
        return {"key": "backtest_only", "text": "The backtest traded but the robot didn't. Was the robot running, "
                "paused by a guard, or did the order get rejected? Check the MT5 Journal / Experts tab."}
    r = real[0]
    diffs = {"entry bp": round((r["entry got"] - bt["entry"]) / bt["entry"] * 1e4 * (1 if bt["side"] == "long" else -1), 2)}
    if bt.get("exit") is not None and r.get("exit got") is not None:
        diffs["exit bp"] = round((bt["exit"] - r["exit got"]) / bt["exit"] * 1e4 * (1 if bt["side"] == "long" else -1), 2)
    if bt.get("result bp") is not None:
        diffs["result bp"] = round(r["result bp"] - bt["result bp"], 2)
    if r["side"] != bt["side"]:
        return {"key": "different", "diffs": diffs,
                "text": f"Different direction: backtest {bt['side']}, robot {r['side']}. The ranges probably differ."}
    same_exit = abs(diffs.get("exit bp", 0)) <= SAME_BP and _exit_kind(r["exit by"]) == _exit_kind(bt["exit by"])
    if abs(diffs["entry bp"]) <= SAME_BP and same_exit:
        return {"key": "same", "diffs": diffs, "text": "Same trade as the backtest (entry and exit within "
                f"{SAME_BP:g} bp). Differences = real costs: spread and slippage."}
    why = []
    if abs(diffs["entry bp"]) > SAME_BP:
        why.append(f"entry {diffs['entry bp']:+.1f} bp worse")
    if not same_exit:
        why.append(f"exit by {r['exit by']} vs backtest {bt['exit by']}")
    return {"key": "differs", "diffs": diffs, "text": "Same direction, but " + ", ".join(why) + "."}


def _exit_kind(reason: str) -> str:
    reason = str(reason or "")
    if reason.startswith("stop"):
        return "stop"
    if reason in ("target", "take profit"):
        return "target"
    return "close"


def timeline(rng, bt, real: list, fomc: bool, news: list, settings: dict) -> list:
    """What happened, in order: the replay shows each line once its time is reached."""
    ev = []
    if news:
        ev.append({"t": None, "kind": "info", "text": "News scheduled today: " + ", ".join(news) + "."})
    if fomc and settings.get("skip_fomc", True):
        ev.append({"t": None, "kind": "info", "text": "FOMC day: the robots skip it (the 14:00 decision whips price)."})
    if rng:
        ev.append({"t": rng["start"], "kind": "range", "text": "9:30 New York: the US session opens; the opening "
                   f"range starts. For {settings['range_minutes']} minutes the robot only watches."})
        ev.append({"t": rng["end"], "kind": "range", "text": f"Range complete: high {rng['high']:g}, low "
                   f"{rng['low']:g} ({rng['width bp']:g} bp wide). The robot places a buy stop at the high and a "
                   "sell stop at the low (one cancels the other)."})
    if bt:
        stop, tgt = bt["stop"], bt["target"]
        ev.append({"t": bt["entry at"], "kind": "backtest", "text": f"Backtest: price breaks the {'high' if bt['side'] == 'long' else 'low'}"
                   f" -> {bt['side']} at {bt['entry']:g}, stop {stop:g} (the other side), "
                   + (f"target {tgt:g} (1R)." if tgt is not None else "no target.")})
        if bt.get("exit at") is not None:
            res = f"{bt['result R']:+.2f} R, {bt['result bp']:+.1f} bp" if bt.get("result R") is not None else ""
            ev.append({"t": bt["exit at"], "kind": "backtest", "text": f"Backtest exit by {bt['exit by']} at {bt['exit']:g} ({res})."})
    for r in real:
        slip = r.get("entry slip bp")
        ev.append({"t": r["opened"], "kind": "robot", "text": f"Robot filled {r['side']} {r['volume']:g} lots at {r['entry got']:g}"
                   + (f" (asked {r['entry asked']:g}, slippage {slip:+.2f} bp)." if slip is not None else ".")})
        xs = r.get("exit slip bp")
        ev.append({"t": r["closed"], "kind": "robot", "text": f"Robot closed by {r['exit by']} at {r['exit got']:g}"
                   + (f" (asked {r['exit asked']:g}, slippage {xs:+.2f} bp)" if xs is not None else "")
                   + f": {r['result bp']:+.1f} bp, profit {r['profit']:+,.2f}."})
    return sorted(ev, key=lambda e: (e["t"] is not None, e["t"] or 0))


def _real_for_day(trades: pd.DataFrame, symbol: str, day: str) -> list:
    if trades is None or trades.empty:
        return []
    m = (trades["symbol"] == symbol) & (trades["opened"].map(ny_day) == day)
    out = []
    for _, r in trades[m].sort_values("opened").iterrows():
        d = {k: _plain(r[k]) for k in TRADE_COLS if k not in ("opened", "closed")}
        out.append(d | {"opened": wall(r["opened"]), "closed": wall(r["closed"])})
    return out


def replay(bars: pd.DataFrame, symbol: str, day: str, trades: pd.DataFrame = None, notes: dict = None,
           settings: dict = None) -> dict:
    """Everything the replay page needs for one market-day (works on made-up candles in tests)."""
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    cfg = dict(ROBOT, **(settings or {}))
    real = _real_for_day(trades, symbol, day)
    if bars is None or bars.empty:
        return {"day": day, "symbol": symbol, "candles": [], "range": None, "backtest": None, "real": real,
                "verdict": compare(None, real) if real else {"key": "nodata", "text": "No candles saved for this day."},
                "timeline": [], "note": (notes or {}).get(key(day, symbol), {"text": "", "tags": []}),
                "settings": cfg, "news": day_events(day)}
    bt, rng, fomc = backtest_day(bars, cfg)
    local = bars.index.tz_convert(NEW_YORK)
    minutes = local.hour * 60 + local.minute
    show = bars[(minutes >= SHOW_FROM) & (minutes < SHOW_TO)]
    candles = [{"time": wall(t), "open": _plain(r.open), "high": _plain(r.high), "low": _plain(r.low),
                "close": _plain(r.close)} for t, r in show.iterrows()]
    news = day_events(day)
    return {"day": day, "symbol": symbol, "candles": candles, "range": rng, "backtest": bt, "real": real,
            "fomc": fomc, "news": news, "verdict": compare(bt, real),
            "timeline": timeline(rng, bt, real, fomc, news, cfg),
            "note": (notes or {}).get(key(day, symbol), {"text": "", "tags": []}), "settings": cfg}


def _plain(v):
    if isinstance(v, (np.floating, float)):
        return None if v != v or np.isinf(v) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    return v


# ---- Web API ---------------------------------------------------------------------------------

def overview() -> dict:
    trades, connected, reason = fetch_real()
    notes = load_notes()
    return {"connected": connected, "reason": reason, "entries": entries(trades, notes),
            "markets": list(ROBOT_MARKETS), "tags": list(TAGS), "settings": ROBOT,
            "saved_trades": int(len(trades))}


def day_payload(ticker: str, day: str) -> dict:
    symbol = clean_symbol(ticker)
    pd.Timestamp(day)
    trades = read_saved()
    if trades.empty:
        trades, _, _ = fetch_real()
    try:
        bars = load_day_bars(ticker, day)
    except (OSError, ValueError, KeyError) as e:
        out = replay(None, symbol, day, trades, load_notes())
        out["verdict"] = {"key": "nodata", "text": f"No candles for {symbol}: {e}"}
        return out
    return replay(bars, symbol, day, trades, load_notes())


# ---- Text version ----------------------------------------------------------------------------

def show_day(p: dict) -> str:
    out = [f"  {p['symbol']}  {p['day']}" + (f"   news: {', '.join(p['news'])}" if p.get("news") else "")]
    for e in p["timeline"]:
        t = "" if e["t"] is None else datetime.fromtimestamp(e["t"], timezone.utc).strftime("%H:%M")
        out.append(f"    {t:>5}  [{e['kind']}] {e['text']}")
    out.append(f"  Verdict: {p['verdict']['text']}")
    return "\n".join(out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    if len(args) >= 2:
        print(show_day(day_payload(args[0], args[1])))
        return
    o = overview()
    if not o["connected"]:
        print(f"  MT5 not connected ({o['reason']}); showing the saved trades.")
    for e in o["entries"]:
        res = "" if e["result bp"] is None else f"{e['result bp']:+7.1f} bp {e['profit']:+10,.2f}"
        print(f"  {e['day']}  {e['symbol']:11s} {','.join(e['sides']):6s} {res}  {','.join(e['exits'])}  {e['note'][:40]}")
    if not o["entries"]:
        print("  No robot trades or notes yet.")


if __name__ == "__main__":
    main()
