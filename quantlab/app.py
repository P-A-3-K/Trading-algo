"""QuantLab web app: a small local web server for the chart and backtests.

    python -m quantlab.app                 # starts on http://127.0.0.1:8000 and opens your browser
    python -m quantlab.app --port 8050 --no-browser
    python -m quantlab.app --phone           # also reachable from your phone on the same Wi-Fi

Pages and data it serves:
    /                                   chart page; choose with the address, e.g.
    /?ticker=QQQ&strategy=SmaCrossover&fast=20&slow=100&tf=5m   (tf: 5m 15m 30m 1h 4h 1d)
    /api/strategies                     every strategy with its settings (for the menus)
    /api/tickers                        tickers already downloaded into data/
    /api/backtest?ticker=SPY&strategy=MeanReversion&entry=1.5   the page's data as JSON
    /optimize?ticker=SPY&strategy=SmaCrossover   parameter sweep: one split, walk-forward,
                                        or mode=scan&tickers=SPY,QQQ&tfs=1d,1h (many markets)
    /api/prop?<chart address>&prop=two_step   prop firm challenge odds at several sizes
    /portfolio                          several strategies in one account (legs=[...] in the address)
    /settings                           Data page: where candles come from; Alpaca keys
    /api/scan/start, /api/scan/status?id=, /api/scan/cancel?id=   a market scan runs in the
                                        background; the page polls for progress

It only listens on 127.0.0.1 (your own computer), so nobody else on your
network can reach it. Built on Python's standard library: nothing to install.
"""
import argparse
import html
import json
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import math

import pandas as pd

from . import chart, optimize, strategies, universe
from . import download as dl

DEFAULT_TICKER = "SPY"
DEFAULT_STRATEGY = "SmaCrossover"


def strategy_from_query(query: dict):
    """Build the strategy the address asks for, e.g. strategy=SmaCrossover&fast=20.

    strategy=none (or empty) means plain candles. Settings the strategy
    doesn't have are ignored, so one address format works for all of them.
    """
    name = query.get("strategy", DEFAULT_STRATEGY)
    if not name or name.lower() == "none":
        return None
    cls = strategies.get(name)
    settings = {k: v for k, v in query.items() if k in cls.all_params() and v != ""}
    return cls(**settings)


RANK_METRICS = ("sharpe", "cagr", "final", "max_dd", "trades", "prop")


def nice_step(span: float, is_int: bool, target: int = 19) -> float:
    """A round step that gives about `target` values across `span`."""
    raw = span / target
    for e in range(-3, 6):                  # smallest round step that is big enough
        for m in (1, 2, 2.5, 5):
            step = m * 10 ** e
            if step >= raw:
                return max(1, int(round(step))) if is_int else step
    return raw


def default_ranges(cls) -> dict:
    """Starting from/to/step for each setting: its allowed range in ~20 round steps.

    Only the first two settings vary by default (the rest stay at their default),
    so a strategy with many settings doesn't start with a huge grid.
    """
    out = {}
    for n, (k, p) in enumerate(cls.all_params().items()):
        if p.is_choice:                                 # pick-one settings: the default only
            out[k] = [p.default]
            continue
        if p.is_bool:                                   # yes/no settings: fixed at default
            out[k] = [int(p.default), int(p.default), 1]
            continue
        lo = p.min if p.min is not None else p.default
        hi = p.max if p.max is not None else p.default
        if n >= 2:
            lo = hi = p.default
        if hi == lo:
            out[k] = [p.default, p.default, 1 if p.is_int else 0.1]
            continue
        step = nice_step(hi - lo, p.is_int)
        start = math.ceil(lo / step) * step
        stop = math.floor(hi / step) * step
        if p.is_int:
            start, stop = int(start), int(stop)
        else:
            start, stop, step = round(start, 6), round(stop, 6), round(step, 6)
        out[k] = [start, stop, step]
    return out


def clean(v):
    """JSON-safe number: NaN/inf -> None, numpy -> float."""
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) or math.isinf(v) else v


COST_FIELDS = {"c_comm": "commission_bps", "c_spread": "spread_bps", "c_ext": "extended_spread_bps",
               "c_slip": "slippage_range", "c_impact": "impact", "c_account": "account"}


def costs_of(query: dict):
    """(preset name, CostModel) from the address: cost=realistic|flat5|none|expensive|custom."""
    from .costs import PRESETS, CostModel
    name = query.get("cost") or "realistic"
    if name == "custom":
        base = CostModel().as_dict()
        for q, field in COST_FIELDS.items():
            if query.get(q, "") != "":
                try:
                    base[field] = float(query[q])
                except ValueError:
                    raise ValueError(f"cost setting {field} must be a number, got {query[q]!r}")
                if base[field] < 0:
                    raise ValueError(f"cost setting {field} can't be negative")
        base["bar_spread"] = False        # your spreads replace the data's own (e.g. another broker's)
        return name, CostModel(**base)
    if name not in PRESETS:
        raise ValueError(f"Unknown cost preset {name!r}. Choose from: {', '.join(PRESETS)}, custom")
    return name, PRESETS[name]


def cost_menu(name: str, model) -> dict:
    from .costs import PRESETS
    return {"preset": name, "values": {q: getattr(model, f) for q, f in COST_FIELDS.items()},
            "presets": {k: {q: getattr(m, f) for q, f in COST_FIELDS.items()} for k, m in PRESETS.items()}}


def timeframe_of(query: dict) -> str:
    return dl.check_timeframe(query.get("tf") or "1d")


TIMEFRAME_MENU = [[k, v[1]] for k, v in dl.TIMEFRAMES.items()]
HISTORY_MENU = [[k, v] for k, v in dl.HISTORY_LABELS.items()]
# How much intraday history to use when the address doesn't say. The chart has to draw
# every candle, so it uses less; sweeps only compute, so they can use more.
CHART_HISTORY = {"5m": "6m", "15m": "1y", "30m": "2y", "1h": "5y", "4h": "all"}
SWEEP_HISTORY = {"5m": "1y", "15m": "2y", "30m": "5y", "1h": "all", "4h": "all"}


def history_of(query: dict, tf: str, page: str = "chart"):
    """The History choice (intraday only): from the address, else the page's default."""
    if tf == "1d":
        return None
    if query.get("hist"):
        return dl.check_history(query["hist"])
    return (CHART_HISTORY if page == "chart" else SWEEP_HISTORY)[tf]


BARS_PER_DAY = {"5m": 192, "15m": 64, "30m": 32, "1h": 16, "4h": 4, "1d": 1}
_SPEED = {}                                  # strategy id -> (file time, seconds per bar)


def seconds_per_bar(cls) -> float:
    """Time one backtest of the strategy (default settings) on 20,000 test bars."""
    import inspect, os
    import numpy as np
    from .backtest import simulate
    try:
        stamp = os.path.getmtime(inspect.getfile(cls))
    except (TypeError, OSError):
        stamp = 0
    hit = _SPEED.get(cls.__name__)
    if hit and hit[0] == stamp:
        return hit[1]
    n = 20_000
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-02 04:00", periods=n, freq="15min", tz="America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = np.r_[c[0], c[:-1]]
    bars = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                         "close": c, "volume": 1000.0}, index=idx)
    t0 = time.perf_counter()
    try:
        simulate(bars, cls().run(bars))
    except Exception:                       # a strategy that can't run on test data: assume slow
        return 5e-5
    per_bar = (time.perf_counter() - t0) / n
    _SPEED[cls.__name__] = (stamp, per_bar)
    return per_bar


def estimate_bars(tf: str, hist) -> int:
    """Roughly how many candles one market has at this timeframe and history."""
    from . import alpaca
    if tf == "1d":
        return 252 * 20
    days = dl.HISTORY.get(hist) or 3650
    if not alpaca.enabled():                 # Yahoo keeps 60 days (5m-30m) or 2 years (1h, 4h)
        days = min(days, 60 if tf in ("5m", "15m", "30m") else 730)
    days = min(days, 3650)                   # Alpaca: since 2016
    return int(days * 252 / 365 * BARS_PER_DAY[tf])


def estimate_payload(query: dict) -> dict:
    """Seconds per combination for one market at each timeframe (for the 'about N s' line)."""
    cls = strategies.get(query.get("strategy") or DEFAULT_STRATEGY)
    per_bar = seconds_per_bar(cls)
    tfs = [t for t in (query.get("tfs") or "").split(",") if t in dl.TIMEFRAMES] or list(dl.TIMEFRAMES)
    return {"per_combo": {tf: per_bar * estimate_bars(tf, history_of(query, tf, "sweep")) + 0.001
                          for tf in tfs}}


def data_info() -> dict:
    """Where intraday candles come from, for the pages' notes and the Data page."""
    from . import alpaca
    return {"alpaca": alpaca.enabled(), "histories": HISTORY_MENU}


PROP_FIELDS = {"p_target": "target", "p_target2": "target2", "p_maxloss": "max_loss",
               "p_daily": "daily_loss"}


def prop_rules_of(query: dict):
    """Challenge rules from the address: prop=two_step|one_step|strict|custom (+ p_* fields, in %)."""
    from dataclasses import replace
    from . import prop
    name = query.get("prop") or "two_step"
    if name != "custom":
        if name not in prop.PRESETS:
            raise ValueError(f"Unknown prop preset {name!r}. Choose from: {', '.join(prop.PRESETS)}, custom")
        return prop.PRESETS[name][1]
    rules = prop.Rules()
    changes = {}
    for q, field in PROP_FIELDS.items():
        if query.get(q, "") != "":
            try:
                v = float(query[q]) / 100
            except ValueError:
                raise ValueError(f"{field} must be a number (in %)")
            if not 0 <= v <= 1 or (v == 0 and field != "target2"):
                raise ValueError(f"{field} must be between 0% and 100%")
            changes[field] = v
    if query.get("p_days", "") != "":
        changes["max_days"] = int(float(query["p_days"]))
    changes["trailing"] = query.get("p_trailing") == "1"
    return replace(rules, **changes)


def prop_payload(query: dict) -> dict:
    """The Prop firm check for the chart's strategy: its own returns (whole history,
    or the training / test period), reshuffled into many futures, at several sizes."""
    from . import prop
    from .backtest import run_backtest, simulate
    from .costs import CostModel
    ticker = dl.clean_ticker(query.get("ticker") or DEFAULT_TICKER)
    strategy = strategy_from_query(query)
    if strategy is None:
        raise ValueError("Pick a strategy first: the check runs on its results.")
    tf = timeframe_of(query)
    bars = dl.load_bars(ticker, tf, history_of(query, tf))
    costs = costs_of(query)[1] or CostModel()
    prepared = costs.prepare(bars)
    strat = simulate(bars, strategy.run(bars), costs=prepared).returns
    bench = run_backtest(bars["close"], pd.Series(1.0, index=bars.index), costs=prepared).returns
    period = query.get("period") or "all"
    if query.get("test_from") and period in ("train", "test"):
        cut = chart.split_index(bars.index, query["test_from"])
        part = slice(None, cut) if period == "train" else slice(cut, None)
        strat, bench = strat.iloc[part], bench.iloc[part]
    rules = prop_rules_of(query)
    out = prop.check(strat, rules)
    out["benchmark"] = prop.check(bench, rules, sizes=[r["size"] for r in out["rows"]])["rows"]
    out["period"] = period
    out["from"], out["to"] = chart.when(strat.index[0]), chart.when(strat.index[-1])
    out["presets"] = {k: {"label": v[0], **{q: round(getattr(v[1], f) * 100, 4) for q, f in PROP_FIELDS.items()},
                          "p_trailing": v[1].trailing, "p_days": v[1].max_days} for k, v in prop.PRESETS.items()}
    return out


def legs_of(query: dict) -> list:
    """Portfolio legs from the address: legs=[{"ticker","tf","strategy","settings","weight" (in %)}]."""
    from .portfolio import Leg
    try:
        raw = json.loads(query.get("legs") or "[]")
    except ValueError:
        raise ValueError("The portfolio in the address is damaged (legs isn't valid JSON).")
    legs = []
    for i, x in enumerate(raw if isinstance(raw, list) else []):
        try:
            ticker = dl.clean_ticker(str(x.get("ticker", "")))
            tf = dl.check_timeframe(str(x.get("tf") or "1d"))
            cls = strategies.get(str(x.get("strategy") or ""))
            settings = {k: v for k, v in (x.get("settings") or {}).items() if k in cls.all_params() and v != ""}
            cls(**settings)                                   # check the settings now
            weight = float(x.get("weight", 0)) / 100
            cost = x.get("cost")
            cost = None if cost in (None, "") else float(cost)
            if cost is not None and not 0 <= cost <= 100:
                raise ValueError("cost per round trip must be between 0 and 100 bp")
        except (ValueError, TypeError, AttributeError) as e:
            raise ValueError(f"Leg {i + 1}: {e}")
        legs.append(Leg(ticker, tf, cls.__name__, settings, weight, cost))
    return legs


def portfolio_payload(query: dict) -> dict:
    """The combined backtest of every leg, as plain data for the page."""
    from . import portfolio as pf
    res = pf.run(legs_of(query), history=query.get("hist") or None, costs=costs_of(query)[1],
                 start=query.get("from") or None)
    curve = lambda r: [{"time": str(d.date()), "value": round(float(v), 2)}
                       for d, v in zip(r.index, chart.START_CAPITAL * (1 + r).cumprod())]
    out = {k: v for k, v in res.items() if k not in ("returns", "low", "bench_returns", "leg_returns")}
    out["curves"] = {"portfolio": curve(res["returns"]), "benchmark": curve(res["bench_returns"]),
                     "legs": {str(i): curve(res["leg_returns"][i]) for i in res["leg_returns"].columns}}
    clean_all = lambda d: {k: (clean_all(v) if isinstance(v, dict) else clean(v) if isinstance(v, float) else v)
                           for k, v in d.items()}
    out["portfolio"], out["benchmark"] = clean_all(out["portfolio"]), clean_all(out["benchmark"])
    out["legs"] = [clean_all(x) for x in out["legs"]]
    return out


def portfolio_prop_payload(query: dict) -> dict:
    from . import portfolio as pf
    from . import prop
    res = pf.run(legs_of(query), history=query.get("hist") or None, costs=costs_of(query)[1],
                 start=query.get("from") or None)
    rules = prop_rules_of(query)
    out = prop.check(pf.prop_source(res), rules)
    out["benchmark"] = prop.check(prop.DailyResults(res["bench_returns"], res["bench_returns"].clip(upper=0)),
                                  rules, sizes=[r["size"] for r in out["rows"]])["rows"]
    out["period"], out["from"], out["to"] = "all", res["start"], res["end"]
    return out


def plan_options(query: dict) -> dict:
    """Fee, account size, profit split, and an optional custom plan, from the address."""
    from . import prop
    num = lambda k, d: float(query[k]) if query.get(k, "") != "" else d
    opts = {"fee": num("plan_fee", 599.0), "account": num("plan_account", 100_000.0),
            "split": num("plan_split", 80.0) / 100, "refund": query.get("plan_refund", "1") == "1"}
    if not (0 <= opts["fee"] <= 100_000 and 1_000 <= opts["account"] <= 10_000_000 and 0 < opts["split"] <= 1):
        raise ValueError("Check the plan settings: fee, account size (1,000+) and profit split (1-100%).")
    plan_list = list(prop.DEFAULT_PLANS)
    if query.get("plan_c"):
        c, f = num("plan_c", 1.0), num("plan_f", 1.0)
        cush = num("plan_cush", 0.0) or None
        if not (0 < c <= 10 and 0 < f <= 10):
            raise ValueError("Plan sizes must be between 0 and 10x.")
        label = f"Your plan: {c:g}x challenge" + (f" ({cush:g}x after -{num('plan_cush_dd', 4.0):g}%)" if cush else "") + f", then {f:g}x"
        plan_list.append(prop.Plan(label, c, f, cush, num("plan_cush_dd", 4.0) / 100))
    opts["plan_list"] = plan_list
    return opts


def chart_returns(query: dict):
    """The chart strategy's returns (whole history, or the training / test period)."""
    from .backtest import simulate
    from .costs import CostModel
    ticker = dl.clean_ticker(query.get("ticker") or DEFAULT_TICKER)
    strategy = strategy_from_query(query)
    if strategy is None:
        raise ValueError("Pick a strategy first: the check runs on its results.")
    tf = timeframe_of(query)
    bars = dl.load_bars(ticker, tf, history_of(query, tf))
    costs = costs_of(query)[1] or CostModel()
    strat = simulate(bars, strategy.run(bars), costs=costs.prepare(bars)).returns
    period = query.get("period") or "all"
    if query.get("test_from") and period in ("train", "test"):
        cut = chart.split_index(bars.index, query["test_from"])
        strat = strat.iloc[:cut] if period == "train" else strat.iloc[cut:]
    return strat


def plan_payload(source, query: dict) -> dict:
    from . import prop
    return prop.plans(source, prop_rules_of(query), **plan_options(query))


def mt5_status() -> dict:
    """Is the MetaTrader5 package installed, and what's been downloaded (no connection made)."""
    from . import mt5
    import importlib.util
    try:
        installed = importlib.util.find_spec("MetaTrader5") is not None
    except (ValueError, ImportError):
        installed = False
    return {"installed": installed, "saved": mt5.saved()}


def settings_payload(local: bool, message: str = "", error: bool = False, key_id: str = "") -> dict:
    from . import alpaca
    keys = alpaca.load_keys()
    return {"alpaca": {"enabled": bool(keys), "key": alpaca.masked(keys[0]) if keys else "",
                       "from": alpaca.keys_source(), "feed": alpaca.preferred_feed()},
            "saved": alpaca.saved(), "local": local, "message": message, "error": error,
            "mt5": mt5_status(),
            "key_id": key_id}


def sweep_request(query: dict):
    """(strategy class, ranges, in-sample share, rank metric) from the optimizer's address."""
    cls = strategies.get(query.get("strategy") or DEFAULT_STRATEGY)
    if not cls.params:
        raise ValueError(f"{cls.name} has no settings to sweep. Pick another strategy.")
    ranges = default_ranges(cls)
    for k, p in cls.all_params().items():
        if p.is_choice and f"{k}_values" in query:      # e.g. trend_tf_values=off,4h
            picks = [v.strip() for v in query[f"{k}_values"].split(",") if v.strip()]
            ranges[k] = [p.coerce(k, v) for v in picks] or [p.default]
        elif f"{k}_from" in query:
            try:
                ranges[k] = [float(query[f"{k}_from"]), float(query[f"{k}_to"]), float(query[f"{k}_step"])]
            except (KeyError, ValueError):
                raise ValueError(f"setting {k}: from / to / step must be numbers")
            if p.is_int or p.is_bool:
                ranges[k] = [int(round(x)) for x in ranges[k]]
    split = float(query.get("split", 0.7))
    rank = query.get("rank", "sharpe")
    if rank not in RANK_METRICS:
        rank = "sharpe"
    return cls, ranges, split, rank


def scan_markets_of(query: dict, ticker: str, tf: str):
    """(tickers, timeframes) for a market scan: tickers=SPY,QQQ&tfs=1d,1h."""
    tickers = [dl.clean_ticker(t) for t in (query.get("tickers") or ticker).split(",") if t.strip()]
    tfs = [dl.check_timeframe(t) for t in (query.get("tfs") or tf).split(",") if t.strip()]
    return list(dict.fromkeys(tickers)), list(dict.fromkeys(tfs))


def optimize_payload(ticker: str, query: dict) -> dict:
    """Everything the optimizer page needs; runs the sweep when query has run=1.
    (A market scan runs in the background instead: see ScanJobs.)"""
    from . import scan
    cls, ranges, split, rank = sweep_request(query)
    mode = query.get("mode") if query.get("mode") in ("wf", "scan") else "split"
    tf = timeframe_of(query)
    intraday = tf != "1d"
    # Walk-forward windows: years on daily bars, trading days on intraday bars
    wf = {"unit": "days" if intraday else "years",
          "train": float(query.get("train", 20 if intraday else 8)),
          "test": float(query.get("test", 5 if intraday else 2)),
          "anchored": query.get("window") == "anchored"}
    cost_name, cost_model = costs_of(query)
    app = {"strategy": cls.__name__, "strategies": strategies_info(), "errors": strategy_errors(),
           "costs": cost_menu(cost_name, cost_model),
           "tickers": universe.menu(dl.cached_tickers()), "ranges": ranges, "split": split,
           "rank": rank, "mode": mode, "wf": wf,
           "max_combos": optimize.WF_MAX_COMBINATIONS if mode == "wf" else optimize.MAX_COMBINATIONS}
    app["timeframes"], app["timeframe"] = TIMEFRAME_MENU, tf
    hist = history_of(query, tf, "sweep")
    app["history"], app["data"] = hist, data_info()
    app["history_explicit"] = query.get("hist") or ""
    s_tickers, s_tfs = scan_markets_of(query, ticker, tf)
    app["scan"] = {"tickers": s_tickers, "tfs": s_tfs, "max_markets": scan.MAX_MARKETS,
                   "max_backtests": scan.MAX_BACKTESTS, "thin_days": scan.THIN_TEST_DAYS}
    if mode == "scan":
        app["max_combos"] = optimize.MAX_COMBINATIONS
    payload = {"ticker": ticker, "timeframe": tf, "intraday": intraday, "app": app, "result": None}
    if mode == "scan":                      # runs from the page via /api/scan/start
        return payload
    if query.get("run") and mode == "wf":
        bars = dl.load_bars(ticker, tf, hist)
        per_year = 252 if wf["unit"] == "days" else 1        # days -> years
        res = optimize.walk_forward(bars, cls, {k: tuple(v) for k, v in ranges.items()},
                                    wf["train"] / per_year, wf["test"] / per_year,
                                    wf["anchored"], rank, costs=cost_model)
        payload["result"] = walk_forward_payload(res, rank)
        return payload
    if query.get("run"):
        bars = dl.load_bars(ticker, tf, hist)
        res = optimize.sweep(bars, cls, {k: tuple(v) for k, v in ranges.items()}, split,
                             costs=cost_model)
        if res.table.empty:
            raise ValueError("No valid combinations: " + (res.skipped[0][1] if res.skipped else "empty grid"))
        P = cls.all_params()
        varied = [k for k, r in ranges.items() if optimize.is_varied(r)]
        def setting(k, v):
            p = P[k]
            return str(v) if p.is_choice else int(v) if (p.is_int or p.is_bool) else float(v)
        rows = [{k: (clean(v) if k not in ranges else setting(k, v))
                 for k, v in row.items()} for row in res.table.to_dict("records")]
        idx = bars.index
        split_pos = idx.get_loc(res.split_date)
        payload["result"] = {
            "rows": rows, "params": varied, "count": len(rows),
            "skipped": len(res.skipped),
            "skip_reason": res.skipped[0][1] if res.skipped else "",
            "seconds": res.seconds,
            "benchmark": {k: clean(v) for k, v in res.benchmark.items()},
            "report": {k: (clean(v) if not isinstance(v, str) else v)
                       for k, v in optimize.overfitting_report(res, "sharpe").items()},
            "axis_values": {k: optimize.axis(P[k], ranges[k]) for k in varied},
            "start": str(res.start.date()), "end": str(res.end.date()),
            "split_date": str(res.split_date.date()),
            "split_at": chart.when(res.split_date),      # exact first test bar, for chart links
            "split_before": str(idx[split_pos - 1].date()),
        }
    return payload


def walk_forward_payload(res, rank: str) -> dict:
    """Walk-forward result as plain data for the page."""
    from .metrics import full_stats
    def curve(r):
        eq = chart.START_CAPITAL * (1 + r).cumprod()
        return [{"time": chart.tkey(d), "value": round(float(v), 2)}
                for d, v in zip(eq.index, eq.values)]
    def stats(r, held=None):
        st = full_stats(r, held)
        return {"final": chart.START_CAPITAL * (1 + st["total_return"]), "cagr": st["cagr"],
                "sharpe": st["sharpe"], "max_dd": st["max_drawdown"],
                "exposure": st.get("time_in_market")}
    when = lambda v: v.strftime("%Y-%m-%d %H:%M") if v.tzinfo is not None else str(v.date())
    folds = [{**{k: (when(v) if hasattr(v, "date") else v) for k, v in f.items()
                 if k != "settings"}, "settings": f["settings"]} for f in res.folds]
    pos_train = [f["train_cagr"] for f in res.folds]
    eff = (sum(f["test_cagr"] for f in res.folds) / sum(pos_train)
           if sum(pos_train) > 0 else None)
    return {
        "mode": "wf", "folds": folds, "params": res.params, "rank": rank,
        "count": res.combos, "skipped": len(res.skipped),
        "skip_reason": res.skipped[0][1] if res.skipped else "",
        "seconds": res.seconds, "start": when(res.returns.index[0]),
        "end": when(res.returns.index[-1]),
        "curves": {"wf": curve(res.returns), "bh": curve(res.benchmark), "hind": curve(res.hindsight)},
        "stats": {"wf": stats(res.returns, res.held), "bh": stats(res.benchmark),
                  "hind": stats(res.hindsight)},
        "hindsight_settings": res.hindsight_settings,
        "distinct_settings": len({tuple(sorted(f["settings"].items())) for f in res.folds}),
        "efficiency": clean(eff),
        "luck": chart.luck_payload(res.returns, res.benchmark),
    }


def strategies_info() -> list:
    """Menu entries: built-ins first, then your strategies/ files (with any problem)."""
    builtin, found = strategies.catalog()
    out = [{"id": c.__name__, "source": "builtin", "file": "", "problem": "", **c.info()}
           for c in builtin]
    out += [{"id": sid, "source": "user", "file": f.file, "problem": f.problem, **f.cls.info()}
            for sid, f in found.strategies.items()]
    return out


def strategy_errors() -> list:
    """Files in strategies/ that couldn't be loaded, for a notice in the app."""
    return [{"file": f, "error": e} for f, e in strategies.catalog()[1].errors]


class ScanJobs:
    """Market scans run in a background thread; the page polls for progress.

    Only a few are kept (they're per-browser-tab and small), oldest dropped first.
    """
    KEEP = 4

    def __init__(self):
        self.jobs, self.lock, self.next_id = {}, threading.Lock(), 1

    def start(self, query: dict) -> str:
        from . import scan
        ticker = dl.clean_ticker(query.get("ticker") or DEFAULT_TICKER)
        cls, ranges, split, rank = sweep_request(query)
        tickers, tfs = scan_markets_of(query, ticker, timeframe_of(query))
        markets = [(t, tf) for t in tickers for tf in tfs]
        _, cost_model = costs_of(query)
        # Check sizes now, so a too-big scan fails at once instead of in the background
        n = len(optimize.grid(cls, {k: tuple(v) for k, v in ranges.items()}))
        if len(markets) > scan.MAX_MARKETS:
            raise ValueError(f"{len(markets)} markets is too many (max {scan.MAX_MARKETS}).")
        if n * len(markets) > scan.MAX_BACKTESTS:
            raise ValueError(f"{len(markets)} markets x {n:,} combinations = {n * len(markets):,} backtests "
                             f"(max {scan.MAX_BACKTESTS:,}). Use bigger steps or fewer markets.")
        with self.lock:
            job_id = str(self.next_id); self.next_id += 1
            job = {"id": job_id, "state": "running", "done": 0, "total": n * len(markets),
                   "label": "Starting", "result": None, "error": None, "cancel": False,
                   "started": time.time()}
            self.jobs[job_id] = job
            for old in list(self.jobs)[:-self.KEEP]:
                if self.jobs[old]["state"] != "running":
                    del self.jobs[old]

        def progress(done, total, label):
            if job["cancel"]:
                raise scan.Cancelled()
            job.update(done=done, total=total, label=label)

        hist = {tf: history_of(query, tf, "sweep") for tf in tfs}

        def work():
            try:
                job["result"] = scan.scan(cls, {k: tuple(v) for k, v in ranges.items()}, markets,
                                          split, rank, costs=cost_model, progress=progress,
                                          load=lambda t, tf: dl.load_bars(t, tf, hist[tf]))
                for m in job["result"]["markets"]:          # chart links use the same history
                    m["hist"] = hist[m["tf"]]
                job["state"] = "done"
            except scan.Cancelled:
                job["state"] = "cancelled"
            except Exception as e:
                traceback.print_exc()
                job["state"], job["error"] = "error", f"{type(e).__name__}: {e}"
        threading.Thread(target=work, daemon=True).start()
        return job_id

    def status(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise ValueError("That scan is no longer available. Run it again.")
        out = {k: v for k, v in job.items() if k != "cancel"}
        out["elapsed"] = time.time() - job["started"]
        return out

    def cancel(self, job_id: str):
        if job_id in self.jobs:
            self.jobs[job_id]["cancel"] = True


SCANS = ScanJobs()


class Handler(BaseHTTPRequestHandler):
    server_version = "QuantLab/1.0"

    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        routes = {"/": self.page, "/optimize": self.optimize_page,
                  "/api/strategies": self.api_strategies,
                  "/api/tickers": self.api_tickers, "/api/backtest": self.api_backtest,
                  "/api/search": self.api_search,
                  "/api/scan/start": self.api_scan_start, "/api/scan/status": self.api_scan_status,
                  "/api/scan/cancel": self.api_scan_cancel,
                  "/settings": self.settings_page, "/api/prop": self.api_prop,
                  "/api/estimate": self.api_estimate,
                  "/api/prop/plan": self.api_prop_plan, "/api/portfolio/plan": self.api_portfolio_plan,
                  "/portfolio": self.portfolio_page, "/api/portfolio": self.api_portfolio,
                  "/api/portfolio/prop": self.api_portfolio_prop,
                  "/robots": self.robots_page, "/api/robots": self.api_robots,
                  "/journal": self.journal_page, "/api/journal": self.api_journal,
                  "/api/journal/day": self.api_journal_day, "/learn": self.learn_page,
                  "/favicon.ico": self.no_content}
        handler = routes.get(url.path)
        if handler is None:
            return self.send_text(HTTPStatus.NOT_FOUND, "Not found")
        try:
            handler(query)
        except ValueError as e:                    # bad ticker, strategy or setting
            self.fail(url.path, HTTPStatus.BAD_REQUEST, str(e))
        except Exception as e:                     # e.g. the download failed
            traceback.print_exc()
            self.fail(url.path, HTTPStatus.INTERNAL_SERVER_ERROR,
                      f"{type(e).__name__}: {e}")

    def is_local(self) -> bool:
        """Only the computer running QuantLab may change keys (not a phone on the Wi-Fi)."""
        return self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def do_POST(self):
        from urllib.parse import parse_qs as parse_form
        from . import alpaca
        if urlparse(self.path).path == "/api/journal/note":
            return self.api_journal_note()
        if urlparse(self.path).path != "/settings":
            return self.send_text(HTTPStatus.NOT_FOUND, "Not found")
        if not self.is_local():
            return self.send_text(HTTPStatus.FORBIDDEN, "Keys can only be changed on the computer running QuantLab.")
        length = min(int(self.headers.get("Content-Length") or 0), 10_000)
        form = {k: v[-1] for k, v in parse_form(self.rfile.read(length).decode("utf-8", "replace")).items()}
        try:
            if form.get("action") == "delete":
                alpaca.delete_keys()
                return self.render_settings("Keys removed. Intraday candles come from Yahoo again.")
            key_id, secret = form.get("key_id", "").strip(), form.get("secret", "").strip()
            if not key_id or not secret:
                raise alpaca.AlpacaError("Paste both the API key ID and the secret key.")
            message, feed = alpaca.test_keys(key_id, secret)
            alpaca.save_keys(key_id, secret, feed)
            self.render_settings(message + " Saved. Open any intraday chart: the first time per ticker "
                                 "downloads its history since 2016 (a minute or two).")
        except alpaca.AlpacaError as e:
            self.render_settings(str(e), error=True, key_id=form.get("key_id", ""))

    def render_settings(self, message: str = "", error: bool = False, key_id: str = ""):
        payload = settings_payload(self.is_local(), message, error, key_id)
        page = (chart.WEB / "settings.html").read_text(encoding="utf-8").replace(
            "/*__DATA__*/null", json.dumps(payload).replace("</", "<\\/"))
        self.send(HTTPStatus.BAD_REQUEST if error else HTTPStatus.OK, chart.PAGE.format(body=page),
                  "text/html; charset=utf-8")

    # ---- routes --------------------------------------------------------------
    def settings_page(self, query):
        self.render_settings()

    def page(self, query):
        ticker = query.get("ticker") or DEFAULT_TICKER
        strategy = strategy_from_query(query)
        cost_name, cost_model = costs_of(query)
        tf = timeframe_of(query)
        payload = chart.build_payload(ticker, strategy, timeframe=tf,
                                      costs=cost_model, history=history_of(query, tf),
                                      test_from=(query.get("test_from") or None) if strategy else None)
        # What the control bar needs: menus, and the current choice to pre-select
        payload["app"] = {
            "strategy": type(strategy).__name__ if strategy else "none",
            "settings": dict(strategy.settings) if strategy else {},
            "strategies": strategies_info(),
            "errors": strategy_errors(),
            "timeframes": TIMEFRAME_MENU,
            "costs": cost_menu(cost_name, cost_model),
            "tickers": universe.menu(dl.cached_tickers()),
            "data": data_info(),
        }
        self.send(HTTPStatus.OK, chart.PAGE.format(body=chart.render_payload(payload)),
                  "text/html; charset=utf-8")

    def optimize_page(self, query):
        ticker = dl.clean_ticker(query.get("ticker") or DEFAULT_TICKER)
        payload = optimize_payload(ticker, query)
        library = (chart.WEB / "vendor" / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
        html_page = (chart.WEB / "optimize.html").read_text(encoding="utf-8").replace(
            "/*__DATA__*/null", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
        ).replace("/*__LIBRARY__*/", library)
        self.send(HTTPStatus.OK, chart.PAGE.format(body=html_page), "text/html; charset=utf-8")

    def api_strategies(self, query):
        self.send_json({"strategies": strategies_info(), "errors": strategy_errors()})

    def api_tickers(self, query):
        self.send_json({"tickers": dl.cached_tickers(),
                        "popular": universe.menu(dl.cached_tickers())})

    def api_search(self, query):
        """Ticker search by name: the popular list first, then Yahoo's live results."""
        from . import search
        q = (query.get("q") or "").strip()
        local = universe.find(q, dl.cached_tickers())
        try:
            remote, error = search.search(q), ""
        except Exception as e:                    # offline or Yahoo unavailable
            remote, error = [], f"Online search unavailable ({type(e).__name__}); showing the built-in list only."
        seen = {r["symbol"] for r in local}
        self.send_json({"query": q, "local": local,
                        "remote": [r for r in remote if r["symbol"] not in seen], "error": error})

    def portfolio_page(self, query):
        payload = {"strategies": strategies_info(), "errors": strategy_errors(),
                   "timeframes": TIMEFRAME_MENU, "data": data_info(),
                   "costs": cost_menu(*costs_of(query)),
                   "tickers": universe.menu(dl.cached_tickers())}
        library = (chart.WEB / "vendor" / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
        page = (chart.WEB / "portfolio.html").read_text(encoding="utf-8").replace(
            "/*__DATA__*/null", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
        ).replace("/*__LIBRARY__*/", library)
        self.send(HTTPStatus.OK, chart.PAGE.format(body=page), "text/html; charset=utf-8")

    def robots_page(self, query):
        page = (chart.WEB / "robots.html").read_text(encoding="utf-8")
        self.send(HTTPStatus.OK, chart.PAGE.format(body=page), "text/html; charset=utf-8")

    def api_robots(self, query):
        """Live snapshot of the demo robots (read-only; MT5 must be open on this computer)."""
        from . import robots
        start = float(query["start"]) if query.get("start") else None
        if start is not None and not start > 0:
            raise ValueError("Starting balance must be a positive number.")
        days = min(max(int(query.get("days") or 90), 1), 3650)
        self.send_json(robots.snapshot(start=start, days=days))

    def journal_page(self, query):
        library = (chart.WEB / "vendor" / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
        page = (chart.WEB / "journal.html").read_text(encoding="utf-8").replace("/*__LIBRARY__*/", library)
        self.send(HTTPStatus.OK, chart.PAGE.format(body=page), "text/html; charset=utf-8")

    def api_journal(self, query):
        """The robot's trades per day + your notes (MT5 if open, else the saved copy)."""
        from . import journal
        self.send_json(journal.overview())

    def api_journal_day(self, query):
        """One market-day: candles, opening range, the backtest's trade, the robot's real trades."""
        from . import journal
        ticker, day = query.get("ticker") or "", query.get("day") or ""
        if not ticker or not day:
            raise ValueError("Pick a market and a day.")
        self.send_json(journal.day_payload(ticker, day))

    def api_journal_note(self):
        """Save a journal note (only from the computer running QuantLab)."""
        from . import journal
        if not self.is_local():
            return self.send_json({"error": "Notes can only be changed on the computer running QuantLab."},
                                  HTTPStatus.FORBIDDEN)
        length = min(int(self.headers.get("Content-Length") or 0), 20_000)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            note = journal.save_note(body.get("day", ""), body.get("symbol", ""), body.get("text", ""),
                                     body.get("tags") or ())
        except (ValueError, TypeError, AttributeError) as e:
            return self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        self.send_json({"ok": True, "note": note})

    def learn_page(self, query):
        page = (chart.WEB / "learn.html").read_text(encoding="utf-8")
        self.send(HTTPStatus.OK, chart.PAGE.format(body=page), "text/html; charset=utf-8")

    def api_portfolio(self, query):
        self.send_json(portfolio_payload(query))

    def api_portfolio_prop(self, query):
        self.send_json(portfolio_prop_payload(query))

    def api_estimate(self, query):
        self.send_json(estimate_payload(query))

    def api_prop_plan(self, query):
        self.send_json(plan_payload(chart_returns(query), query))

    def api_portfolio_plan(self, query):
        from . import portfolio as pf
        res = pf.run(legs_of(query), history=query.get("hist") or None, costs=costs_of(query)[1],
                     start=query.get("from") or None)
        self.send_json(plan_payload(pf.prop_source(res), query))

    def api_prop(self, query):
        self.send_json(prop_payload(query))

    def api_scan_start(self, query):
        self.send_json({"id": SCANS.start(query)})

    def api_scan_status(self, query):
        self.send_json(SCANS.status(query.get("id", "")))

    def api_scan_cancel(self, query):
        SCANS.cancel(query.get("id", ""))
        self.send_json({"ok": True})

    def api_backtest(self, query):
        ticker = query.get("ticker") or DEFAULT_TICKER
        tf = timeframe_of(query)
        self.send_json(chart.build_payload(ticker, strategy_from_query(query),
                                           timeframe=tf, history=history_of(query, tf),
                                           costs=costs_of(query)[1],
                                           test_from=query.get("test_from") or None))

    def no_content(self, query):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    # ---- helpers -------------------------------------------------------------
    def fail(self, path, status, message):
        if path.startswith("/api/"):
            return self.send_json({"error": message}, status)
        self.send(status, error_page(message), "text/html; charset=utf-8")

    def send(self, status, body: str, content_type: str):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, obj, status=HTTPStatus.OK):
        self.send(status, json.dumps(obj, separators=(",", ":")), "application/json")

    def send_text(self, status, text):
        self.send(status, text, "text/plain; charset=utf-8")

    def log_message(self, fmt, *args):            # one short line per request
        print(f"  {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")


def error_page(message: str) -> str:
    return chart.PAGE.format(body=f"""<title>QuantLab Error</title>
<style>
:root {{ --bg:#f6f7f9; --panel:#fff; --fg:#15191f; --muted:#5d6673; --line:#dfe3e8; --down:#c8423b; --accent:#2f5fd0; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#0f1216; --panel:#151a20; --fg:#e6e9ee;
  --muted:#8b95a3; --line:#262d36; --down:#ef6a61; --accent:#7aa2ff; color-scheme: dark; }} }}
:root[data-theme="dark"] {{ --bg:#0f1216; --panel:#151a20; --fg:#e6e9ee; --muted:#8b95a3; --line:#262d36;
  --down:#ef6a61; --accent:#7aa2ff; color-scheme: dark; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }}
main {{ max-width:640px; margin:10vh auto; padding-inline:max(16px, env(safe-area-inset-left, 0px)); }}
.box {{ background:var(--panel); border:1px solid var(--line); border-left:4px solid var(--down); border-radius:8px; padding:16px 20px; }}
h1 {{ font-size:20px; margin:0 0 8px; }} code {{ font-family:ui-monospace, monospace; }} a {{ color:var(--accent); }}
</style>
<main><div class="box"><h1>That didn't work</h1><p><code>{html.escape(message)}</code></p>
<p><a href="javascript:history.back()">Go back</a> &nbsp;·&nbsp; <a href="/">Start over with SPY</a></p></div></main>""")


def make_server(host="127.0.0.1", port=8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def lan_addresses() -> list:
    """This computer's addresses that other devices can reach (Wi-Fi/LAN, Tailscale).

    Leaves out 127.x (this computer only) and 169.254.x (no network).
    """
    import socket
    found = []
    try:                                   # the address used for the default route
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))   # no packet is sent for UDP connect
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    out = []
    for ip in found:
        if ip not in out and not ip.startswith(("127.", "169.254.", "0.")):
            out.append(ip)
    return out


def describe_address(ip: str) -> str:
    """Which kind of network an address belongs to, for the start-up message."""
    a, b = (int(x) for x in ip.split(".")[:2])
    if a == 100 and 64 <= b <= 127:
        return "Tailscale (works from anywhere on your Tailscale devices)"
    if a == 192 and b == 168 or a == 10 or a == 172 and 16 <= b <= 31:
        return "same Wi-Fi / home network"
    return "network"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the QuantLab web app.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = only this computer (default)")
    ap.add_argument("--phone", action="store_true",
                    help="also allow other devices (your phone) on your network to connect")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = ap.parse_args(argv)
    host = "0.0.0.0" if args.phone else args.host
    server = make_server(host, args.port)
    port = server.server_address[1]
    local = f"http://127.0.0.1:{port}/"
    print(f"QuantLab is running at {local}  (press Ctrl+C to stop)")
    if host == "0.0.0.0":
        addrs = lan_addresses()
        print()
        if addrs:
            print("  On your phone, open one of these in the browser:")
            for ip in addrs:
                print(f"      http://{ip}:{port}/      ({describe_address(ip)})")
        else:
            print("  Couldn't find this computer's network address. Run 'ipconfig' and use")
            print(f"  the IPv4 address it shows: http://<that address>:{port}/")
        print()
        print("  Your phone must be on the same Wi-Fi (or on Tailscale).")
        print("  NOTE: there is no password, so anyone on this network can open QuantLab")
        print("  while this window is open. Fine at home; don't use it on public Wi-Fi.")
        print()
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(local,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
