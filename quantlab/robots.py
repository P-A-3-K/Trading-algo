"""Robot dashboard: what the demo robots are doing, against FTMO's limits and our decision rule.

    python -m quantlab.robots            # the same numbers as text (MT5 open and logged in)

The web page is  /robots  in the app (start.bat). One snapshot holds:
  * the account: balance, equity, starting balance (first deposit, or the one you type in);
  * FTMO's limits: max loss (10% of the start) and daily loss (5% of the start below the
    balance at midnight Prague time), with the money left before each one is hit; the robot's
    own guards (daily 3.5%, total 8%) and the cushion (size drops to 1x at -4%);
  * open robot positions and the closed trades (asked vs got price, from quantlab.fills);
  * the real cost per round trip vs the decision rule set on 2026-12-02 (<= 2 bp buy,
    2-2.5 bp buy at plan size only, > 2.5 bp don't buy);
  * the shadow AI filter's verdicts (data/live/orb_shadow.csv) next to the real trades.
Read-only: nothing here sends orders or changes the robots.

MT5 times: the Python package gives deal times on the BROKER's clock. FTMO's clock is New York
+ 7 hours (the robot's ServerMinusNewYorkHours), so times are converted with that offset.
"""
import sys
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import fills as F

PRAGUE = "Europe/Prague"              # FTMO resets the daily loss at midnight CE(S)T
NEW_YORK = "America/New_York"
SERVER_MINUS_NY = 7
DEAL_BALANCE = 2                      # MT5 deal type of deposits / withdrawals

FTMO = {"max_loss": 0.10, "daily_loss": 0.05, "target": 0.10}
ROBOT = {"daily_guard": 0.035, "total_guard": 0.08, "cushion": 0.04}
COST_RULE = [(2.0, "buy", "Buy the challenge: plan as is."),
             (2.5, "careful", "Buy only at the plan's size, no increase."),
             (float("inf"), "no", "Don't buy yet: cut costs first (drop the dearest market / check slippage).")]
JUDGE_AT = 120                        # trades: the decision waits for about this many
ROUGH_BELOW = 30

_LOCK = threading.Lock()              # the MetaTrader5 package is not thread-safe


def server_to_utc(t, offset: int = SERVER_MINUS_NY) -> pd.DatetimeIndex:
    """Broker-clock times (epoch seconds, or timestamps labelled UTC) -> real UTC."""
    t = pd.DatetimeIndex(pd.to_datetime(t, unit="s") if np.issubdtype(np.asarray(t).dtype, np.number)
                         else pd.to_datetime(t, utc=True))
    naive = (t.tz_localize(None) if t.tz is not None else t) - pd.Timedelta(hours=offset)
    return naive.tz_localize(NEW_YORK, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC")


def day_start(now_utc: pd.Timestamp) -> pd.Timestamp:
    """Last midnight in Prague, in UTC: when FTMO's daily loss limit resets."""
    return now_utc.tz_convert(PRAGUE).normalize().tz_convert("UTC")


def cost_verdict(cost_bp, trades: int) -> dict:
    if cost_bp is None or cost_bp != cost_bp or trades == 0:
        return {"key": "wait", "text": "No closed robot trades yet.", "cost": None, "trades": trades}
    for limit, key, text in COST_RULE:
        if cost_bp <= limit:
            break
    if trades < ROUGH_BELOW:
        sure = f"Only {trades} trades: still rough, don't decide on it."
    elif trades < JUDGE_AT:
        sure = f"{trades} of ~{JUDGE_AT} trades: getting there."
    else:
        sure = f"{trades} trades: enough to decide."
    return {"key": key, "text": text, "sure": sure, "cost": float(cost_bp), "trades": trades}


def limits(start: float, balance: float, equity: float, day_balance: float) -> dict:
    """Floors (equity levels) of FTMO's rules and the robot's guards, with the room left above each."""
    lines = [
        ("ftmo_max", "FTMO max loss", start * (1 - FTMO["max_loss"]), "fail"),
        ("ftmo_daily", "FTMO daily loss", day_balance - start * FTMO["daily_loss"], "fail"),
        ("robot_total", "Robot stops for good", start * (1 - ROBOT["total_guard"]), "guard"),
        ("robot_daily", "Robot pauses for today (about)", day_balance * (1 - ROBOT["daily_guard"]), "guard"),
        ("cushion", "Size drops to the cushion", start * (1 - ROBOT["cushion"]), "info"),
    ]
    out = []
    for key, label, level, kind in lines:
        room = equity - level
        out.append({"key": key, "label": label, "level": level, "kind": kind, "room": room,
                    "room_pct": room / start * 100, "hit": bool(room <= 0)})
    target = start * (1 + FTMO["target"])
    return {"floors": out, "target": target, "to_target": target - equity,
            "progress_pct": (equity - start) / (target - start) * 100}


def amount(d) -> float:
    return float(d.profit + d.commission + getattr(d, "fee", 0.0) + d.swap)


def build(acc, deals, orders, positions, *, start=None, now=None, days: int = 90, half_spreads=None,
          notional=None, shadow_log=None, offset: int = SERVER_MINUS_NY) -> dict:
    """The dashboard snapshot from raw MT5 objects (works on made-up objects in tests)."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    deals = sorted(deals or (), key=lambda d: d.time)
    when = server_to_utc([d.time for d in deals], offset) if deals else pd.DatetimeIndex([], tz="UTC")
    deposits = [d for d in deals if d.type == DEAL_BALANCE]
    if not start:
        start = float(deposits[0].profit) if deposits else float(acc.balance)
    midnight = day_start(now)
    since = sum(amount(d) for d, t in zip(deals, when) if t >= midnight)
    day_balance = float(acc.balance) - since

    # balance after every deal (the account's history), then today's equity
    curve, bal = [], float(acc.balance) - sum(amount(d) for d in deals)
    for d, t in zip(deals, when):
        bal += amount(d)
        if amount(d):                                           # entries move nothing
            curve.append({"t": int(t.timestamp()), "balance": round(bal, 2)})
    curve.append({"t": int(now.timestamp()), "balance": round(float(acc.balance), 2),
                  "equity": round(float(acc.equity), 2)})

    # P/L per Prague day (closed trades + swaps), most recent first
    daily = {}
    for d, t in zip(deals, when):
        if d.type != DEAL_BALANCE:
            k = t.tz_convert(PRAGUE).strftime("%Y-%m-%d")
            daily[k] = daily.get(k, 0.0) + amount(d)
    days_pl = [{"day": k, "pl": round(v, 2), "pct": v / start * 100} for k, v in sorted(daily.items(), reverse=True)]

    open_pos = []
    for p in positions or ():
        if not F.is_ours(p.magic):
            continue
        open_pos.append({"symbol": p.symbol, "side": "long" if p.type == 0 else "short", "volume": p.volume,
                         "open": p.price_open, "now": p.price_current, "sl": p.sl or None, "tp": p.tp or None,
                         "profit": float(p.profit + p.swap),
                         "opened": int(server_to_utc([p.time], offset)[0].timestamp())})

    cutoff = now - pd.Timedelta(days=days)
    recent = [d for d, t in zip(deals, when) if t >= cutoff]
    trips = F.round_trips(orders or (), recent)
    trades, summ, overall = [], pd.DataFrame(), None
    if not trips.empty:
        trips["opened"] = server_to_utc(trips["opened"], offset)
        trips["closed"] = server_to_utc(trips["closed"], offset)
        trips["notional"] = [notional(s, v, p) if notional else np.nan
                             for s, v, p in zip(trips["symbol"], trips["volume"], trips["entry got"])]
        halves = half_spreads or {}
        summ = F.summary(trips, {s: halves.get(s, np.nan) for s in trips["symbol"].unique()}, F.assumed_costs())
        c = summ["cost per trip bp"].dropna()
        if len(c):
            overall = float(np.average(c, weights=summ.loc[c.index, "trades"]))
        for _, r in trips.sort_values("closed", ascending=False).iterrows():
            trades.append({k: _plain(r[k]) for k in ("symbol", "side", "entry by", "entry slip bp", "exit by",
                                                     "exit slip bp", "result bp", "profit")}
                          | {"opened": int(r["opened"].timestamp()), "closed": int(r["closed"].timestamp())})
    shadow = shadow_part(shadow_log, trips)
    return {
        "connected": True, "now": int(now.timestamp()),
        "account": {"company": getattr(acc, "company", ""), "server": getattr(acc, "server", ""),
                    "currency": getattr(acc, "currency", ""), "demo": getattr(acc, "trade_mode", 0) != 2,
                    "balance": float(acc.balance), "equity": float(acc.equity), "start": float(start),
                    "day_balance": day_balance, "today": float(acc.equity) - day_balance,
                    "day_start": int(midnight.timestamp())},
        "limits": limits(float(start), float(acc.balance), float(acc.equity), day_balance),
        "positions": open_pos, "curve": curve, "days": days_pl[:15], "trades": trades,
        "costs": _table(summ), "verdict": cost_verdict(overall, len(trips)), "shadow": shadow, "window": days,
    }


def shadow_part(log, trips) -> dict:
    """Today's (latest) verdicts and the take-vs-skip comparison on real trades."""
    if log is None or len(log) == 0:
        return {"latest": [], "date": None, "compare": [], "paired": 0}
    log = log.copy()
    log["date"] = log["date"].astype(str)
    date = log["date"].max()
    latest = [{k: _plain(r[k]) for k in ("market", "side", "probability", "verdict")}
              for _, r in log[log["date"] == date].iterrows()]
    comp = []
    if trips is not None and len(trips):
        from . import orb_shadow
        res = orb_shadow.compare(log, trips)
        comp = [{"verdict": v} | {k: _plain(r[k]) for k in res.columns} for v, r in res.iterrows()]
    return {"latest": latest, "date": date, "compare": comp,
            "paired": int(sum(c["trades"] for c in comp if c["verdict"] in ("take", "skip")))}


def _plain(v):
    if isinstance(v, (np.floating, float)):
        return None if v != v or np.isinf(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _table(df: pd.DataFrame) -> list:
    if df.empty:
        return []
    return [{"symbol": s} | {k: _plain(r[k]) for k in df.columns} for s, r in df.iterrows()]


def read_shadow_log():
    from . import orb_shadow
    try:
        return pd.read_csv(orb_shadow.log_path(), dtype={"date": str})
    except (OSError, ValueError):
        return None


def snapshot(start=None, days: int = 90, offset: int = SERVER_MINUS_NY) -> dict:
    """Live snapshot from the open MT5 terminal; a short 'not connected' answer if there is none."""
    from . import mt5 as M
    with _LOCK:
        try:
            mt5, _ = M.connect()
        except Exception as e:
            return offline(str(e))
        acc = mt5.account_info()
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(datetime(2015, 1, 1), now + timedelta(days=1)) or ()
        orders = mt5.history_orders_get(now - timedelta(days=days + 2), now + timedelta(days=1)) or ()
        positions = mt5.positions_get() or ()
        symbols = {d.symbol for d in deals if d.symbol}
        halves = {s: F.half_spread_bps(s, mt5) for s in symbols}
        return build(acc, deals, orders, positions, start=start, days=days, half_spreads=halves,
                     notional=lambda s, v, p: F.notional(mt5, s, v, p), shadow_log=read_shadow_log(),
                     offset=offset)


def offline(reason: str) -> dict:
    """No MT5 here (e.g. the home PC with the terminal closed): show only the shadow log."""
    return {"connected": False, "reason": reason, "shadow": shadow_part(read_shadow_log(), None)}


def show(s: dict) -> str:
    if not s.get("connected"):
        return f"  MT5 not connected: {s.get('reason', '')}"
    a, cur = s["account"], s["account"]["currency"]
    out = [f"  {a['company']} · {a['server']} · {'demo' if a['demo'] else 'REAL'}",
           f"  Balance {a['balance']:,.2f} {cur}   equity {a['equity']:,.2f}   start {a['start']:,.2f}   "
           f"today {a['today']:+,.2f}", "", "  Room left before each limit (equity):"]
    for f in s["limits"]["floors"]:
        out.append(f"    {f['label']:32s} {f['level']:>12,.2f}   room {f['room']:>+11,.2f} ({f['room_pct']:+.2f}%)"
                   + ("   HIT" if f["hit"] else ""))
    v = s["verdict"]
    cost = "-" if v["cost"] is None else f"{v['cost']:.2f} bp"
    out += ["", f"  Cost per round trip: {cost} over {v['trades']} trades -> {v['text']} {v.get('sure', '')}"]
    return "\n".join(out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    start = float(args[args.index("--start") + 1]) if "--start" in args else None
    print(show(snapshot(start)))


if __name__ == "__main__":
    main()
