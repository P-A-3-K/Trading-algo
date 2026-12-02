"""ORB ranked by the higher-timeframe narrative: should trades WITH the bigger trend risk more?

    python -m quantlab.orb_narrative                  # 11 ETFs (Alpaca 5m), robot's ORB, cost 2 bp
    python -m quantlab.orb_narrative --cost 1.5
    python -m quantlab.orb_narrative EWG QQQ GLD      # only these

Every ORB trade (the robot's rules: 60-minute range, target 1R, skip FOMC) gets the day's
NARRATIVE score, from daily and weekly candles known before the open (yesterday's close and
earlier, regular hours only). Four votes, each +1 (up), -1 (down) or 0, averaged to -1 ... +1:
  * price vs its 50-day average      * the last 20 days' move
  * the weekly close vs its 10-week average (last finished week)
  * the market regime layer on daily candles (uptrend / downtrend / range)
Alignment = score x the trade's side: "with" (>= +0.5), "against" (<= -0.5), else "neutral".
Settings fixed before testing (docs/RESEARCH_LOG.md, 2026-12-02).
  1. Per-trade check: edge per trade (bp of the position, before costs) by alignment, A = 2017-2024
     and B = 2025-today. The idea only lives if "with" clearly beats "against" in BOTH periods.
  2. Sizing test: with 1.5x, neutral 1x, against 0.5x, rescaled so the AVERAGE size is unchanged
     (otherwise "better" would just be more leverage). Portfolio vs the plain robot, after --cost bp
     per round trip, equal risk per market, 10% volatility in A.
"""
import sys

import numpy as np
import pandas as pd

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "EWG", "EWJ", "GLD", "SLV", "USO", "FXE", "FXY"]
PORTFOLIO = ["EWG", "QQQ", "GLD"]
ROBOT = {"range_minutes": 60, "rr": 1.0, "skip_fomc": True}
TILT = {"with": 1.5, "neutral": 1.0, "against": 0.5}
TARGET_VOL = 0.10


def daily_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Regular-hours (9:30-16:00 New York) daily candles from intraday ones, indexed by date."""
    ny = bars.index.tz_convert("America/New_York")
    m = ny.hour * 60 + ny.minute
    reg = bars[(m >= 9 * 60 + 30) & (m < 16 * 60)]
    day = pd.DatetimeIndex(reg.index.tz_convert("America/New_York").date)
    g = reg.groupby(day)
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last(), "volume": g["volume"].sum()})


def narrative(daily: pd.DataFrame) -> pd.DataFrame:
    """Per day: the four votes and the score, using only days BEFORE it (known before the open)."""
    from strategies.market_regime import regime_table
    c = daily["close"]
    v_sma = np.sign(c - c.rolling(50).mean())
    v_mom = np.sign(c / c.shift(20) - 1)
    wk = c.resample("W-FRI").last().dropna()
    w = np.sign(wk - wk.rolling(10).mean())
    w.index = w.index + pd.Timedelta(days=1)                    # a week is known after its Friday
    v_week = w.reindex(c.index.union(w.index)).ffill().reindex(c.index)
    state = regime_table(daily.reset_index(drop=True))["state"].to_numpy()
    v_reg = pd.Series(np.select([state == "up", state == "down"], [1.0, -1.0], 0.0), index=c.index)
    votes = pd.DataFrame({"sma50": v_sma, "mom20": v_mom, "regime": v_reg}).shift(1)      # yesterday's close
    votes["weekly"] = v_week                                   # already only finished weeks
    votes = votes[["sma50", "mom20", "weekly", "regime"]]
    votes["score"] = votes.mean(axis=1, skipna=False)
    return votes


def trades(bars: pd.DataFrame) -> pd.DataFrame:
    """The robot's ORB trades: day, side, size (share of the leg), gross result in bp of the position."""
    from . import strategies
    out = strategies.get("OpeningRangeBreakout")(**ROBOT).run(bars)
    rows = [{"time": t.entry_date, "side": t.side, "size": t.size,
             "gross_bp": t.side * (t.exit_price / t.entry_price - 1) * 1e4}
            for t in (out.trades or []) if t.exit_price is not None]
    T = pd.DataFrame(rows, columns=["time", "side", "size", "gross_bp"])
    T["day"] = pd.DatetimeIndex(pd.DatetimeIndex(T["time"]).tz_convert("America/New_York").date) if len(T) else []
    return T


def label(T: pd.DataFrame, votes: pd.DataFrame) -> pd.DataFrame:
    T = T.copy()
    T["score"] = votes["score"].reindex(pd.DatetimeIndex(T["day"])).to_numpy()
    T["align"] = T["score"] * T["side"]
    T["alignment"] = np.select([T["align"] >= 0.5, T["align"] <= -0.5], ["with", "against"], "neutral")
    T["period"] = np.where(T["day"] >= B_START, "B", np.where(T["day"] >= A_START, "A", "-"))
    return T[T["score"].notna() & (T["period"] != "-")]


def by_alignment(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ("with", "neutral", "against", "all"):
        g0 = T if name == "all" else T[T["alignment"] == name]
        row = {"alignment": name}
        for per in ("A", "B"):
            g = g0[g0["period"] == per]
            n = len(g)
            row[f"{per} trades"] = n
            row[f"{per} win %"] = (g.gross_bp > 0).mean() * 100 if n else np.nan
            row[f"{per} edge bp"] = g.gross_bp.mean() if n else np.nan
            row[f"{per} +/-"] = 1.96 * g.gross_bp.std() / np.sqrt(n) if n > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("alignment")


def tilt(T: pd.DataFrame) -> pd.Series:
    """Size multipliers, rescaled so their average over period A is 1 (same average risk)."""
    m = T["alignment"].map(TILT).astype(float)
    return m / m[T["period"] == "A"].mean()


def daily_returns(T: pd.DataFrame, cost_bp: float, mult=None) -> pd.Series:
    m = 1.0 if mult is None else mult
    r = T["size"] * m * (T["gross_bp"] - cost_bp) / 1e4
    return r.groupby(pd.DatetimeIndex(T["day"])).sum()


def portfolio(legs: dict) -> dict:
    """Equal risk per market (weights from A), scaled to 10% volatility in A; stats for A and B."""
    df = pd.DataFrame(legs).sort_index().fillna(0.0)
    df = df[df.index >= A_START]
    a = df[df.index < B_START]
    w = 1 / a.std().replace(0, np.nan)
    w = (w / w.sum()).fillna(0)
    mix = (df * w).sum(axis=1)
    sd = mix[mix.index < B_START].std()
    mix = mix * (TARGET_VOL / np.sqrt(252) / sd) if sd > 0 else mix
    out = {}
    for per, part in (("A", mix[mix.index < B_START]), ("B", mix[mix.index >= B_START])):
        eq = (1 + part).cumprod()
        years = len(part) / 252
        out[f"sharpe {per}"] = part.mean() / part.std() * np.sqrt(252) if part.std() > 0 else np.nan
        out[f"return/yr {per}"] = eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
        out[f"worst DD {per}"] = (eq / eq.cummax() - 1).min()
    return out


def compare(all_trades: dict, cost_bp: float) -> pd.DataFrame:
    rows = []
    for name, use_tilt in (("robot (same size)", False), ("narrative sizing 1.5/1/0.5", True)):
        legs = {t: daily_returns(T, cost_bp, tilt(T) if use_tilt else None) for t, T in all_trades.items()}
        rows.append({"version": name, **portfolio(legs)})
    return pd.DataFrame(rows).set_index("version")


def show_align(s: pd.DataFrame) -> str:
    t = s.copy().astype(object)
    for c in s.columns:
        f = "{:,.0f}" if c.endswith("trades") else ("{:+.2f}" if "bp" in c else "{:.1f}")
        t[c] = [("" if v != v else f.format(v)) for v in s[c]]
    return t.to_string()


def show_port(p: pd.DataFrame) -> str:
    t = p.copy().astype(object)
    for c in p.columns:
        t[c] = [(f"{v:.2f}" if c.startswith("sharpe") else f"{v * 100:.1f}%") for v in p[c]]
    return t.to_string()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost = 2.0
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    from .intraday_edges import load_alpaca
    labelled = {}
    for t in [a.upper() for a in args] or ETFS:
        try:
            bars = load_alpaca(t)
            T = label(trades(bars), narrative(daily_bars(bars)))
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        labelled[t] = T
        share = T["alignment"].value_counts(normalize=True) * 100
        print(f"  {t:5s} {len(T):5,d} trades   with {share.get('with', 0):.0f}%  neutral {share.get('neutral', 0):.0f}%"
              f"  against {share.get('against', 0):.0f}%", flush=True)
    if not labelled:
        return
    groups = [("ALL MARKETS", list(labelled))]
    ours = [t for t in PORTFOLIO if t in labelled]
    if ours and len(ours) < len(labelled):
        groups.append(("OUR 3 MARKETS (EWG, QQQ, GLD)", ours))
    print(f"\nRobot's ORB (60m, target 1R, skip FOMC). Edge per trade in bp of the position BEFORE costs; "
          f"+/- = rough 95% range. A = 2017-24, B = 2025+.")
    for title, names in groups:
        T = pd.concat([labelled[t] for t in names], ignore_index=True)
        print(f"\n{title}: edge by alignment with the narrative\n" + show_align(by_alignment(T)))
        print(f"\n{title}: portfolio after {cost:g} bp per round trip (10% volatility in A)\n"
              + show_port(compare({t: labelled[t] for t in names}, cost)))


if __name__ == "__main__":
    main()
