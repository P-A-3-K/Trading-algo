"""ORB filter in SHADOW MODE: log a daily take/skip verdict next to the real trades, change nothing.

    python -m quantlab.orb_shadow train     # once: train the filter on all ORB trades -> data/ai/orb_filter.pkl
    python -m quantlab.orb_shadow today     # daily after ~10:50 New York: log today's verdicts
    python -m quantlab.orb_shadow report    # later, with MT5 open: verdicts vs the robots' real trades

The filter (choice fixed in docs/RESEARCH_LOG.md, 2026-12-01): gradient boosting on the ORB
meta-labelling readings WITHOUT the long/short preference and WITHOUT volume readings; "take" = the
model's probability is in the best 80% of its training trades. It is trained on the ETF stand-ins
(US100 <- QQQ, GER40 <- EWG, gold <- GLD) and judged on the robots' real FTMO trades.
Nothing here touches MT5 or the robots: verdicts only go to data/live/orb_shadow.csv.
Needs Alpaca keys (Data page) and scikit-learn; `train` also needs the AI datasets
(python -m quantlab.ai_dataset build).
"""
import pickle
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import ai_dataset as AD
from . import download as dl
from . import orb_meta as OM

MARKETS = {"US100.cash": "QQQ", "GER40.cash": "EWG", "XAUUSD": "GLD"}
RANGE_MINUTES = 60
DROP = ("side", "volume")
KEEP = 0.8
COST_BP = 1.0
NOT_BEFORE = 10 * 60 + 50                     # New York minutes: the 10:30 candle is surely in by then
RECENT_DAYS = 420                             # history used to compute today's readings
LOG_COLUMNS = ["date", "market", "etf", "side", "probability", "cutoff", "verdict", "trained_until", "logged_utc"]


def model_path():
    return dl.DATA_DIR / "ai" / "orb_filter.pkl"


def log_path():
    return dl.DATA_DIR / "live" / "orb_shadow.csv"


def make_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.04, max_iter=300, min_samples_leaf=300,
                                          l2_regularization=2.0, early_stopping=True, validation_fraction=0.15,
                                          random_state=0)


def train(tickers=None, loader=None, data_loader=None, progress=print) -> dict:
    """Train on every ORB trade of the ETFs (all history) and save model + cut-off."""
    if loader is None:
        from .intraday_edges import load_alpaca as loader
    data_loader = data_loader or (lambda t: pd.read_pickle(AD.path(t)))
    parts = []
    for t in tickers or AD.ETFS:
        try:
            T = OM.trades_with_context(loader(t), data_loader(t), RANGE_MINUTES)
        except Exception as e:
            progress(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        T.insert(0, "ticker", t)
        progress(f"  {t:6s} {len(T):6,d} ORB trades")
        parts.append(T)
    if not parts:
        raise ValueError("no training data (build the AI datasets first)")
    T = pd.concat(parts, ignore_index=True)
    cols = OM.inputs(T, DROP)
    num = T[cols].apply(pd.to_numeric, errors="coerce")
    cols = [c for c in cols if num[c].nunique() >= 2]          # constant / empty readings can't help (and
    X = num[cols].to_numpy(float)                              # trip the model's binning)
    y = (T.gross_bp > COST_BP).astype(float).to_numpy()
    model = make_model().fit(X, y)
    p = model.predict_proba(X)[:, 1]
    bundle = {"model": model, "cols": cols, "cutoff": float(np.quantile(p, 1 - KEEP)), "keep": KEEP,
              "trained_until": str(pd.DatetimeIndex(T["day"]).max().date()), "trades": len(T),
              "range_minutes": RANGE_MINUTES, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    model_path().parent.mkdir(parents=True, exist_ok=True)
    with open(model_path(), "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def load_model() -> dict:
    if not model_path().exists():
        raise FileNotFoundError(f"No filter yet: run  python -m quantlab.orb_shadow train  ({model_path()})")
    with open(model_path(), "rb") as f:
        return pickle.load(f)


def verdicts(bundle: dict, etf_bars: pd.DataFrame, day: pd.Timestamp) -> list:
    """[(side, probability or None)] for a long and a short breakout on `day` (None = no 10:30 data)."""
    data = AD.build(etf_bars)
    if data.empty:
        return [(1, None), (-1, None)]
    t = pd.DatetimeIndex(data["time"])
    days = pd.to_datetime((t.tz_convert("America/New_York") if t.tz is not None else t).date)
    if not ((days == day) & (data["minute"] == bundle["range_minutes"]).to_numpy()).any():
        return [(1, None), (-1, None)]
    T = pd.DataFrame({"day": [day, day], "side": [1, -1]})
    X = OM.add_context(T, etf_bars, data, bundle["range_minutes"])
    for c in bundle["cols"]:
        if c not in X:
            X[c] = np.nan
    p = bundle["model"].predict_proba(X[bundle["cols"]].apply(pd.to_numeric, errors="coerce").to_numpy(float))[:, 1]
    return [(1, float(p[0])), (-1, float(p[1]))]


def already_logged(date: str) -> set:
    if not log_path().exists():
        return set()
    log = pd.read_csv(log_path(), dtype=str)
    return set(log.loc[log["date"] == date, "market"])


def today(now=None, loader=None, progress=print) -> pd.DataFrame:
    """Log today's verdicts for every market (once per day). Returns the rows written."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    ny = now.tz_convert("America/New_York")
    date = ny.strftime("%Y-%m-%d")
    if ny.hour * 60 + ny.minute < NOT_BEFORE:
        progress(f"  Too early ({ny:%H:%M} New York): run after 10:50 New York.")
        return pd.DataFrame(columns=LOG_COLUMNS)
    bundle = load_model()
    if loader is None:
        from .intraday_edges import load_alpaca as loader
    done = already_logged(date)
    rows = []
    for market, etf in MARKETS.items():
        if market in done:
            progress(f"  {market}: already logged for {date}")
            continue
        if ny.weekday() >= 5:
            res = [(1, None), (-1, None)]
        else:
            bars = loader(etf)
            bars = bars[bars.index >= bars.index[-1] - pd.Timedelta(days=RECENT_DAYS)]
            res = verdicts(bundle, bars, pd.Timestamp(date))
        for side, p in res:
            verdict = "no data / closed" if p is None else ("take" if p >= bundle["cutoff"] else "skip")
            rows.append({"date": date, "market": market, "etf": etf, "side": "long" if side > 0 else "short",
                         "probability": "" if p is None else round(p, 4), "cutoff": round(bundle["cutoff"], 4),
                         "verdict": verdict, "trained_until": bundle["trained_until"],
                         "logged_utc": now.strftime("%Y-%m-%d %H:%M")})
            progress(f"  {date} {market:11s} {'long' if side > 0 else 'short':5s} "
                     f"{'' if p is None else f'p={p:.3f}':9s} -> {verdict}")
    out = pd.DataFrame(rows, columns=LOG_COLUMNS)
    if len(out):
        log_path().parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(log_path(), mode="a", header=not log_path().exists(), index=False)
    return out


def compare(log: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """Pair each real robot trade with that day's verdict for its market and side; results by verdict."""
    if log.empty or trips.empty:
        return pd.DataFrame()
    t = trips.copy()
    opened = pd.DatetimeIndex(pd.to_datetime(t["opened"], utc=True)).tz_convert("America/New_York")
    t["date"] = opened.strftime("%Y-%m-%d")
    t = t.rename(columns={"symbol": "market"})
    m = t.merge(log[["date", "market", "side", "verdict", "probability"]], on=["date", "market", "side"], how="left")
    m["verdict"] = m["verdict"].fillna("not logged")
    rows = []
    for v, g in m.groupby("verdict"):
        rows.append({"verdict": v, "trades": len(g), "win %": (g["result bp"] > 0).mean() * 100,
                     "avg result bp": g["result bp"].mean(), "total bp": g["result bp"].sum()})
    out = pd.DataFrame(rows).set_index("verdict")
    out.attrs["paired"] = m
    return out


def report(days: int = 120) -> str:
    from . import fills as F
    if not log_path().exists():
        return "  No shadow log yet (python -m quantlab.orb_shadow today runs daily)."
    log = pd.read_csv(log_path(), dtype={"date": str})
    trips, _ = F.report(days)
    if trips.empty:
        return "  No robot trades yet in that period."
    res = compare(log, trips)
    lines = ["Real robot trades by the filter's verdict that day (result in bp of the position, after the "
             "real spread and slippage; commission not included):", res.round(2).to_string()]
    take, skip = res.index.isin(["take"]), res.index.isin(["skip"])
    if take.any() and skip.any():
        lines.append(f"\n  take - skip: {res.loc['take', 'avg result bp'] - res.loc['skip', 'avg result bp']:+.2f} bp "
                     f"per trade. Judge only after ~60+ trades; one month is noise.")
    return "\n".join(lines)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else ""
    try:
        if cmd == "train":
            print("Training the ORB filter on all ETF history (a few minutes)...", flush=True)
            b = train()
            print(f"  Saved {model_path()}: {b['trades']:,} trades up to {b['trained_until']}, "
                  f"cut-off p >= {b['cutoff']:.4f} (best {b['keep']:.0%}).")
        elif cmd == "today":
            today()
        elif cmd == "report":
            print(report())
        else:
            print(__doc__)
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"  {e}")


if __name__ == "__main__":
    main()
