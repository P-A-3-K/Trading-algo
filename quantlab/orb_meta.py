"""ORB meta-labelling: can the context at 10:30 tell which ORB breakouts are worth taking?

    python -m quantlab.orb_meta                 # 11 ETFs (needs data/ai/*.pkl.gz and Alpaca 5m data)
    python -m quantlab.orb_meta --cost 1.0 --range 60
    python -m quantlab.orb_meta --no-side --no-volume   # robustness: no long bias / CFD-compatible readings

The trades: our ORB (60-minute range, no target, US session) on each ETF. For every trade, the
readings of the AI dataset at the 10:30 decision moment of that day (known BEFORE the breakout
orders go out) plus ORB facts (range width and volume vs normal, overnight gap). Directional
readings are multiplied by the trade's side, so "+" means "in the breakout's direction"
(e.g. breakout with the daily trend, above yesterday's value for a long).

A model (logistic regression and gradient boosting, cautious settings) is trained on 2017-2024
trades to estimate "does this breakout win?", then ranks the 2025+ trades it never saw. We keep the
best 80% / 60% / 40% (cut-offs set from 2017-24) and compare the edge per trade (bp of the position)
with taking every trade. It only counts if keeping fewer trades raises the edge in 2025+.
"""
import sys

import numpy as np
import pandas as pd

from . import ai_dataset as AD
from . import download as dl

A_START, B_START = AD.A_START, AD.B_START
PORTFOLIO = ["EWG", "QQQ", "GLD"]
KEEP = (1.0, 0.8, 0.6, 0.4)
# readings whose meaning flips with the trade's direction (centre, then x side)
DIRECTIONAL = {"since_open": 0, "last_hour": 0, "gap": 0, "vp_prev_pos": 0.5, "vp_comp_pos": 0.5,
               "vp_prev_poc_dist": 0, "vp_dev_poc_dist": 0, "reg1d_structure": 0.5, "reg1h_structure": 0.5,
               "reg15m_structure": 0.5, "leg1h_leg_dir": 0, "leg15m_leg_dir": 0, "reg1d_box_pos": 0.5}
NEUTRAL = ["rel_volume", "vol_level", "vp_density", "reg1d_efficiency", "reg1h_efficiency", "reg15m_efficiency",
           "reg1d_compression", "reg1h_compression", "reg15m_compression", "weekday", "fvg5m_open_near"]


def trades_with_context(bars: pd.DataFrame, data: pd.DataFrame, range_minutes: int = 60) -> pd.DataFrame:
    """ORB trades of one market joined with that day's 10:30 readings, side-adjusted."""
    from . import strategies
    out = strategies.get("OpeningRangeBreakout")(range_minutes=range_minutes, rr=0.0).run(bars)
    rows = [{"time": t.entry_date, "side": t.side, "gross_bp": t.side * (t.exit_price / t.entry_price - 1) * 1e4}
            for t in (out.trades or []) if t.exit_price is not None]
    T = pd.DataFrame(rows, columns=["time", "side", "gross_bp"])
    if T.empty:
        return T
    T["day"] = pd.to_datetime(pd.DatetimeIndex(T["time"]).tz_convert("America/New_York").date)
    return add_context(T, bars, data, range_minutes)


def add_context(T: pd.DataFrame, bars: pd.DataFrame, data: pd.DataFrame, range_minutes: int = 60) -> pd.DataFrame:
    """Add the model's inputs to rows with a 'day' (date) and a 'side' (+1 long / -1 short): that day's
    readings at the end of the opening range, directional ones multiplied by the side."""
    from .orb_inplay import day_features
    T = T.copy()
    f = day_features(bars, range_minutes)[["or_range", "rel_volume", "rel_range"]]
    f.columns = ["orb_range", "orb_rel_volume", "orb_rel_range"]
    T = T.join(f, on="day")
    d = data.copy()
    tt = pd.DatetimeIndex(d["time"])
    d["day"] = pd.to_datetime((tt.tz_convert("America/New_York") if tt.tz is not None else tt).date)
    d = d[d["minute"] == range_minutes].drop_duplicates("day").set_index("day")
    s = T["side"].to_numpy(float)
    ctx = d.reindex(T["day"])
    for col, centre in DIRECTIONAL.items():
        if col in ctx:
            T[f"with_{col}"] = (pd.to_numeric(ctx[col], errors="coerce").to_numpy() - centre) * s
    for k in ("1d", "1h", "15m"):
        if f"reg{k}_up" in ctx:
            T[f"with_trend{k}"] = (pd.to_numeric(ctx[f"reg{k}_up"], errors="coerce").to_numpy()
                                   - pd.to_numeric(ctx[f"reg{k}_down"], errors="coerce").to_numpy()) * s
    for tf in ("5m", "1h"):
        if f"fvg{tf}_bull_dist" in ctx:
            bull = pd.to_numeric(ctx[f"fvg{tf}_bull_dist"], errors="coerce").to_numpy()
            bear = pd.to_numeric(ctx[f"fvg{tf}_bear_dist"], errors="coerce").to_numpy()
            T[f"opposing_gap_{tf}"] = np.where(s > 0, bear, bull)     # gap in the way of the breakout
            T[f"supporting_gap_{tf}"] = np.where(s > 0, bull, bear)
    for col in NEUTRAL:
        if col in ctx:
            T[col] = pd.to_numeric(ctx[col], errors="coerce").to_numpy()
    return T


VOLUME_READINGS = ("vp_", "with_vp_", "orb_rel_volume", "rel_volume")   # need real volume (not on CFDs)


def inputs(T: pd.DataFrame, drop: tuple = ()) -> list:
    """The model's inputs. drop: "side" (no long/short preference) and/or "volume" (only readings
    that FTMO's CFD data could also give: no volume profile, no volume ratios)."""
    cols = [c for c in T.columns if c not in ("time", "day", "gross_bp", "ticker", "period", "y")
            and not c.startswith("p_")]
    if "side" in drop:
        cols = [c for c in cols if c != "side"]
    if "volume" in drop:
        cols = [c for c in cols if not c.startswith(VOLUME_READINGS)]
    return cols


def evaluate(T: pd.DataFrame, cost_bp: float = 1.0, markets=None, drop: tuple = ()) -> dict:
    """Train on A, rank B; per model: keep-fraction table for A and B, plus B's ranking quality."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = T.copy()
    d = pd.DatetimeIndex(T["day"])
    T["period"] = np.where(d >= B_START, "B", np.where(d >= A_START, "A", "-"))
    T = T[T.period != "-"].reset_index(drop=True)
    T["y"] = (T.gross_bp > cost_bp).astype(float)
    cols = inputs(T, drop)
    A = T[T.period == "A"]
    X = lambda df: df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    models = {
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.05, max_iter=2000)),
        "boosting": HistGradientBoostingClassifier(max_depth=2, learning_rate=0.04, max_iter=300,
                                                   min_samples_leaf=300, l2_regularization=2.0, early_stopping=True,
                                                   validation_fraction=0.15, random_state=0),
    }
    results = {}
    for name, model in models.items():
        model.fit(X(A), A["y"].to_numpy())
        T[f"p_{name}"] = model.predict_proba(X(T))[:, 1]
        cut = {k: np.quantile(T.loc[T.period == "A", f"p_{name}"], 1 - k) for k in KEEP}
        rows = []
        for per in ("A", "B"):
            P = T[T.period == per]
            if markets:
                P = P[P.ticker.isin(markets)]
            years = max(1e-9, (P.day.max() - P.day.min()).days / 365.25) if len(P) else np.nan
            for k in KEEP:
                kept = P[P[f"p_{name}"] >= cut[k]] if k < 1 else P
                rows.append({"period": per, "keep": f"best {k:.0%}" if k < 1 else "all trades",
                             "trades/yr": len(kept) / years, "win %": (kept.gross_bp > 0).mean() * 100,
                             "edge bp": kept.gross_bp.mean(),
                             "+/-": 1.96 * kept.gross_bp.std() / np.sqrt(len(kept)) if len(kept) > 1 else np.nan,
                             "net bp": kept.gross_bp.mean() - cost_bp,
                             "net bp/yr": (kept.gross_bp - cost_bp).sum() / years})
        B = T[T.period == "B"]
        auc = roc_auc_score(B["y"], B[f"p_{name}"]) if B["y"].nunique() == 2 else np.nan
        table = pd.DataFrame(rows).set_index(["period", "keep"])
        weights = None
        if name == "logistic":
            w = pd.Series(model[-1].coef_[0], index=cols)
            weights = w.reindex(w.abs().sort_values(ascending=False).index).head(10)
        results[name] = {"table": table, "auc_B": auc, "weights": weights}
    return results


def show(results: dict, title: str) -> str:
    out = [title]
    for name, r in results.items():
        t = r["table"].copy().astype(object)
        for c in r["table"].columns:
            f = "{:,.0f}" if c in ("trades/yr", "net bp/yr") else ("{:+.2f}" if "bp" in c else "{:.1f}")
            t[c] = [("" if v != v else f.format(v)) for v in r["table"][c]]
        out += [f"\n=== {name} === (ranking quality on 2025+, AUC: {r['auc_B']:.3f}; 0.5 = no skill)", t.to_string()]
        if r["weights"] is not None:
            out += ["Strongest readings (+ = makes a winning breakout more likely):", r["weights"].round(3).to_string()]
    return "\n".join(out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost, rng = 1.0, 60
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    if "--range" in args:
        i = args.index("--range"); rng = int(args[i + 1]); args = args[:i] + args[i + 2:]
    drop = tuple(x for x, flag in (("side", "--no-side"), ("volume", "--no-volume")) if flag in args)
    tickers = [a for a in args if not a.startswith("--")] or AD.ETFS
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
    except ImportError as e:
        print(f"  scikit-learn can't be loaded: {e}. Install: .venv\\Scripts\\python -m pip install scikit-learn")
        return
    from .intraday_edges import load_alpaca
    parts = []
    for t in tickers:
        if not AD.path(t).exists():
            print(f"  skip {t}: no AI dataset (python -m quantlab.ai_dataset build {t})")
            continue
        try:
            T = trades_with_context(load_alpaca(t), pd.read_pickle(AD.path(t)), rng)
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        T.insert(0, "ticker", t)
        print(f"  {t:6s} {len(T):6,d} ORB trades", flush=True)
        parts.append(T)
    if not parts:
        return
    T = pd.concat(parts, ignore_index=True)
    head = (f"ORB {rng}-minute range. Edge = average result per trade in bp of the position, before costs; "
            f"net = after {cost} bp. Cut-offs for 'best x%' set from 2017-24 predictions.")
    if drop:
        head += "\nVARIANT: without " + " and ".join(
            {"side": "the long/short preference ('side')", "volume": "volume-based readings (CFD-compatible)"}[d]
            for d in drop)
    text = show(evaluate(T, cost, drop=drop), f"{head}\n\nALL {len(parts)} MARKETS")
    text += "\n\n" + show(evaluate(T, cost, PORTFOLIO, drop), "OUR 3 MARKETS (EWG, QQQ, GLD)")
    print()
    print(text)
    p = dl.DATA_DIR / "ai" / ("orb_meta_report" + "".join(f"_no_{d}" for d in drop) + ".txt")
    p.write_text(text, encoding="utf-8")
    print(f"\n  Saved in {p}")


if __name__ == "__main__":
    main()
