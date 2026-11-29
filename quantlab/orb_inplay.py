"""ORB "in play" test: is the opening range breakout's edge concentrated on unusually active days?

    python -m quantlab.orb_inplay                    # 11 ETFs, 30-minute range
    python -m quantlab.orb_inplay SPY QQQ GLD --cost 1.5
    python -m quantlab.orb_inplay MT5:US100.cash      # MT5 tick volume works too (relative)

Research (Zarattini et al., 2024) found ORB works mainly on stocks "in play": unusual activity
right after the open. For each ORB trade (same rules as before: 30-minute range, no target,
stop at the other side, flat at the close) this records, all known at 10:00 when the range ends:
  * relative volume: volume of 9:30-10:00 / average of the previous 14 days' 9:30-10:00;
  * relative range: the opening range's height / the average regular-hours range of the
    previous 14 days.
Trades are split into thirds (low / medium / high) by each measure, boundaries set from
2017-2024 only. If "in play" matters, the edge per trade rises from low to high in BOTH periods.
Edge per trade in bp (1/100 %) of the position, before costs and after --cost bp per round
trip (FTMO's measured ~1 bp). Saved in data/edges/orb_inplay.csv.
"""
import sys

import numpy as np
import pandas as pd

from . import download as dl

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "EWG", "EWJ", "GLD", "SLV", "USO", "FXE", "FXY"]
LOOKBACK = 14
OPEN, RANGE_END, CLOSE = 9 * 60 + 30, 10 * 60, 16 * 60


def day_features(bars: pd.DataFrame, range_minutes: int = 30) -> pd.DataFrame:
    """Per New York trading day: opening-range volume/height and their ratios to the previous 14 days."""
    ny = bars.index.tz_convert("America/New_York")
    m = (ny.hour * 60 + ny.minute).to_numpy()
    day = pd.Index(ny.date)
    rth = (m >= OPEN) & (m < CLOSE)
    in_or = (m >= OPEN) & (m < OPEN + range_minutes)
    df = pd.DataFrame({"day": day, "high": bars["high"].to_numpy(float), "low": bars["low"].to_numpy(float),
                       "volume": bars["volume"].to_numpy(float), "close": bars["close"].to_numpy(float)})
    o = df[in_or].groupby("day").agg(or_high=("high", "max"), or_low=("low", "min"), or_vol=("volume", "sum"),
                                     or_close=("close", "last"))
    r = df[rth].groupby("day").agg(day_high=("high", "max"), day_low=("low", "min"))
    f = o.join(r, how="inner")
    f["day_range"] = (f.day_high - f.day_low) / f.or_close
    f["or_range"] = (f.or_high - f.or_low) / f.or_close
    prev_vol = f["or_vol"].shift(1).rolling(LOOKBACK, min_periods=5).mean()        # previous days only
    prev_rng = f["day_range"].shift(1).rolling(LOOKBACK, min_periods=5).mean()
    f["rel_volume"] = f["or_vol"] / prev_vol
    f["rel_range"] = f["or_range"] / prev_rng
    f.index = pd.to_datetime(f.index)
    return f[["or_range", "rel_volume", "rel_range"]]


def trades(bars: pd.DataFrame, range_minutes: int = 30) -> pd.DataFrame:
    """ORB trades (same rules as strategies/orb.py, rr=0) with gross result in bp and the day's features."""
    from . import strategies
    out = strategies.get("OpeningRangeBreakout")(range_minutes=range_minutes, rr=0.0).run(bars)
    rows = [{"time": t.entry_date, "side": t.side, "size": t.size,
             "gross_bp": t.side * (t.exit_price / t.entry_price - 1) * 1e4}
            for t in (out.trades or []) if t.exit_price is not None]
    tr = pd.DataFrame(rows, columns=["time", "side", "size", "gross_bp"])
    if tr.empty:
        return tr
    f = day_features(bars, range_minutes)
    tr["day"] = pd.to_datetime(pd.DatetimeIndex(tr["time"]).tz_convert("America/New_York").date)
    return tr.join(f, on="day")


def summarize(tr: pd.DataFrame, cost_bp: float = 1.0) -> pd.DataFrame:
    tr = tr.dropna(subset=["rel_volume", "rel_range"]).copy()
    d = pd.DatetimeIndex(tr["day"])
    tr["period"] = np.where(d >= B_START, "B", np.where(d >= A_START, "A", "before"))
    tr = tr[tr.period != "before"]
    d = pd.DatetimeIndex(tr["day"])
    a = tr[tr.period == "A"]
    rows = []

    def add(name, mask):
        row = {"group": name}
        for per in ("A", "B"):
            g = tr[mask & (tr.period == per)]
            n = len(g)
            dp = d[(tr.period == per).to_numpy()]
            years = max(1e-9, (dp.max() - dp.min()).days / 365.25) if len(dp) else np.nan
            row[f"{per} trades"] = n
            row[f"{per} per yr"] = n / years if n else np.nan
            row[f"{per} win %"] = (g.gross_bp > 0).mean() * 100 if n else np.nan
            row[f"{per} edge bp"] = g.gross_bp.mean() if n else np.nan
            row[f"{per} +/-"] = 1.96 * g.gross_bp.std() / np.sqrt(n) if n > 1 else np.nan
            row[f"{per} net bp"] = g.gross_bp.mean() - cost_bp if n else np.nan
        rows.append(row)

    add("all trades", tr.index == tr.index)
    for col, label in (("rel_volume", "relative volume"), ("rel_range", "relative range")):
        lo, hi = a[col].quantile([1 / 3, 2 / 3]).to_numpy() if len(a) else (np.nan, np.nan)
        add(f"{label}: low third", tr[col] <= lo)
        add(f"{label}: middle third", (tr[col] > lo) & (tr[col] <= hi))
        add(f"{label}: HIGH third", tr[col] > hi)
    va = a["rel_volume"].quantile(2 / 3) if len(a) else np.nan
    ra = a["rel_range"].quantile(2 / 3) if len(a) else np.nan
    add("BOTH high (in play)", (tr.rel_volume > va) & (tr.rel_range > ra))
    add("neither high", (tr.rel_volume <= va) & (tr.rel_range <= ra))
    return pd.DataFrame(rows).set_index("group")


def show(s: pd.DataFrame) -> str:
    t = s.copy().astype(object)
    for c in s.columns:
        f = "{:,.0f}" if c.endswith("trades") or c.endswith("per yr") else ("{:+.2f}" if "bp" in c else "{:.1f}")
        t[c] = [("" if v != v else f.format(v)) for v in s[c]]
    return t.to_string()


def run(tickers, range_minutes=30, loader=None, progress=print) -> pd.DataFrame:
    if loader is None:
        from .intraday_edges import load_alpaca
        loader = lambda t: dl.load_bars(t, "5m") if t.upper().startswith(("MT5:", "CSV:")) else load_alpaca(t)
    parts = []
    for t in tickers:
        try:
            tr = trades(loader(t), range_minutes)
        except Exception as e:
            progress(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        tr.insert(0, "ticker", t)
        progress(f"  {t:8s} {len(tr):6,d} trades")
        parts.append(tr)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost, rng = 1.0, 30
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    if "--range" in args:
        i = args.index("--range"); rng = int(args[i + 1]); args = args[:i] + args[i + 2:]
    print(f"ORB in-play test: {rng}-minute opening range, 5-minute data...")
    tr = run(args or ETFS, rng)
    if tr.empty:
        print("  No trades. Are the Alpaca keys set (Data page)?")
        return
    print()
    print(f"Edge per trade in bp of the position (before costs); net = after {cost} bp per round trip. "
          f"+/- = rough 95% range. A = 2017-24, B = 2025+. Thirds set from A.")
    print(show(summarize(tr, cost)))
    path = dl.DATA_DIR / "edges" / "orb_inplay.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    tr.to_csv(path, index=False)
    print(f"\n  Every trade saved in {path}")


if __name__ == "__main__":
    main()
