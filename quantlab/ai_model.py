"""AI model: learn "up X or down X first" from the chart's readings; judge it on years it never saw.

    python -m quantlab.ai_model                     # all built datasets (data/ai/*.pkl.gz)
    python -m quantlab.ai_model SPY QQQ GLD --cost 1.5 --all-moments

Needs scikit-learn (.venv\\Scripts\\python -m pip install scikit-learn) and the datasets from
python -m quantlab.ai_dataset build.

  * Trained on A = 2017-2024 only (moments with a clear "up" or "down" outcome).
  * Models: logistic regression (transparent: which readings push up/down) and gradient boosting
    (combinations; shallow trees, big leaves, so it can't memorise much).
  * Judged on B = 2025-today: accuracy, calibration (said 56% -> was it ~56%?), and a trading test:
    trade only confident moments (p >= threshold: long; p <= 1 - threshold: short), at most one
    trade per market per day (the first confident moment) unless --all-moments; +1 R target first,
    -1 R stop first, the 16:00 result for timeouts, -1 R for "unclear" (both in one 5m candle);
    minus --cost bp per round trip (converted into R with each moment's step).
The same numbers on A are shown for comparison: much better on A than on B = memorised, not learned.
"""
import sys

import numpy as np
import pandas as pd

from . import ai_dataset as AD

THRESHOLDS = (0.52, 0.54, 0.56, 0.58, 0.60)
NOT_INPUTS = {"ticker", "time", "outcome", "result", "step_bp", "period", "y"}


def prepare(D: pd.DataFrame) -> pd.DataFrame:
    D = D.copy()
    t = pd.DatetimeIndex(D["time"])
    t = t.tz_convert("America/New_York").tz_localize(None) if t.tz is not None else t
    D["period"] = np.where(t >= AD.B_START, "B", np.where(t >= AD.A_START, "A", "-"))
    D["day"] = t.normalize()
    D = D[D.period != "-"].reset_index(drop=True)
    D["y"] = np.where(D.outcome == "up", 1.0, np.where(D.outcome == "down", 0.0, np.nan))
    return D


def inputs(D: pd.DataFrame) -> list:
    return [c for c in D.columns if c not in NOT_INPUTS | {"day"}]


def fit_models(D: pd.DataFrame):
    """-> {'logistic': model, 'boosting': model}, trained on period A's decided moments."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cols = inputs(D)
    train = D[(D.period == "A") & D.y.notna()]
    X = train[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = train["y"].to_numpy()
    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.05, max_iter=2000))
    logit.fit(X, y)
    boost = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400, min_samples_leaf=500,
                                           l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                           random_state=0)
    boost.fit(X, y)
    return {"logistic": logit, "boosting": boost}, cols


def predict(model, D: pd.DataFrame, cols: list) -> np.ndarray:
    if not len(D):
        return np.array([])
    X = D[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return model.predict_proba(X)[:, 1]


def quality(D: pd.DataFrame, p: np.ndarray) -> dict:
    """Accuracy and log loss on decided moments, vs always guessing the training base rate."""
    m = D.y.notna().to_numpy()
    y, q = D.y.to_numpy()[m], np.clip(p[m], 1e-6, 1 - 1e-6)
    base = 0.5 if not len(y) else D.attrs.get("train_base", y.mean())
    acc = ((q >= 0.5) == (y == 1)).mean() if len(y) else np.nan
    naive = max(y.mean(), 1 - y.mean()) if len(y) else np.nan
    ll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)) if len(y) else np.nan
    ll0 = -np.mean(y * np.log(base) + (1 - y) * np.log(1 - base)) if len(y) else np.nan
    return {"moments": int(m.sum()), "accuracy %": acc * 100, "naive %": naive * 100,
            "log loss": ll, "naive log loss": ll0}


def calibration(D: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    m = D.y.notna().to_numpy()
    edges = np.array([0, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 1.0])
    b = np.digitize(p[m], edges[1:-1])
    y = D.y.to_numpy()[m]
    rows = []
    for k in range(len(edges) - 1):
        sel = b == k
        if sel.sum():
            rows.append({"model said": f"{edges[k] * 100:.0f}-{edges[k + 1] * 100:.0f}%", "moments": int(sel.sum()),
                         "avg said %": p[m][sel].mean() * 100, "up came first %": y[sel].mean() * 100})
    return pd.DataFrame(rows).set_index("model said")


def trade_test(D: pd.DataFrame, p: np.ndarray, cost_bp: float = 1.5, one_per_day: bool = True) -> pd.DataFrame:
    """Results of trading only confident moments, per threshold."""
    r_up = np.select([D.outcome == "up", D.outcome == "down", D.outcome == "timeout"],
                     [1.0, -1.0, D.result.fillna(0.0)], -1.0)                # unclear counts as a loss
    r_dn = np.select([D.outcome == "down", D.outcome == "up", D.outcome == "timeout"],
                     [1.0, -1.0, -D.result.fillna(0.0)], -1.0)
    cost_r = cost_bp / D.step_bp.to_numpy()
    years = max(1e-9, (D.day.max() - D.day.min()).days / 365.25) if len(D) else np.nan
    rows = []
    for th in THRESHOLDS:
        side = np.where(p >= th, 1, np.where(p <= 1 - th, -1, 0))
        T = pd.DataFrame({"ticker": D.ticker, "day": D.day, "time": D.time, "side": side,
                          "R": np.where(side > 0, r_up, r_dn) - cost_r})
        T = T[T.side != 0]
        if one_per_day:
            T = T.sort_values("time").groupby(["ticker", "day"], sort=False).head(1)
        daily = T.groupby("day").R.sum()
        rows.append({"threshold": f">= {th:.0%}", "trades": len(T), "per year": len(T) / years,
                     "win %": (T.R > 0).mean() * 100 if len(T) else np.nan,
                     "avg R": T.R.mean() if len(T) else np.nan,
                     "R per year": T.R.sum() / years if len(T) else np.nan,
                     "Sharpe": daily.mean() / daily.std() * np.sqrt(252) if len(daily) > 2 and daily.std() > 0 else np.nan})
    return pd.DataFrame(rows).set_index("threshold")


def logistic_weights(model, cols: list, top: int = 12) -> pd.Series:
    coef = model[-1].coef_[0]
    s = pd.Series(coef, index=cols)
    return s.reindex(s.abs().sort_values(ascending=False).index).head(top)


def fmt(df: pd.DataFrame) -> str:
    t = df.copy().astype(object)
    for c in df.columns:
        f = "{:,.0f}" if c in ("trades", "moments", "per year") else ("{:+.3f}" if c in ("avg R",) else
             ("{:+.1f}" if c == "R per year" else ("{:.2f}" if c in ("Sharpe",) else "{:.1f}")))
        t[c] = [("" if v != v else f.format(v)) for v in df[c]]
    return t.to_string()


def report(D: pd.DataFrame, cost_bp: float = 1.5, one_per_day: bool = True) -> str:
    D = prepare(D)
    models, cols = fit_models(D)
    D.attrs["train_base"] = D.loc[(D.period == "A") & D.y.notna(), "y"].mean()
    out = [f"{len(D):,} moments, {len(cols)} readings. Trained on A (2017-24), judged on B (2025+)."]
    for name, model in models.items():
        out.append(f"\n=== {name} ===")
        q = {}
        for per in ("A", "B"):
            part = D[D.period == per]
            part.attrs["train_base"] = D.attrs["train_base"]
            q[per] = quality(part, predict(model, part, cols))
        out.append(pd.DataFrame(q).T.round(4).to_string())
        B = D[D.period == "B"]
        pB = predict(model, B, cols)
        out.append("\nCalibration on B (unseen):")
        out.append(fmt(calibration(B, pB)))
        for per in ("B", "A"):
            part = D[D.period == per]
            out.append(f"\nTrading test on {per}{' (unseen)' if per == 'B' else ' (training years: optimistic)'}, "
                       f"{cost_bp} bp costs, {'one trade per market per day' if one_per_day else 'every confident moment'}:")
            out.append(fmt(trade_test(part, predict(model, part, cols), cost_bp, one_per_day)))
        if name == "logistic":
            out.append("\nStrongest readings (logistic weights on standardised readings; + = pushes towards up):")
            out.append(logistic_weights(model, cols).round(3).to_string())
    return "\n".join(out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost = 1.5
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    one = "--all-moments" not in args
    tickers = [a for a in args if not a.startswith("--")] or AD.ETFS
    try:
        import sklearn  # noqa: F401
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401  (loads its compiled parts)
    except ImportError as e:
        print("  scikit-learn can't be loaded: " + str(e).splitlines()[0][:200])
        print("  Install it with:  .venv\\Scripts\\python -m pip install scikit-learn")
        print("  If it IS installed and Windows blocks one of its files (Smart App Control / Application")
        print("  Control policy), run the model on the trading server instead (copy data\\ai there).")
        return
    parts = [pd.read_pickle(AD.path(t)) for t in tickers if AD.path(t).exists()]
    if not parts:
        print("  No datasets yet: run  python -m quantlab.ai_dataset build  first.")
        return
    print("Training (a minute or two)...", flush=True)
    text = report(pd.concat(parts, ignore_index=True), cost, one)
    print(text)
    p = AD.path("model_report").with_suffix("").with_suffix(".txt")
    p.write_text(text, encoding="utf-8")
    print(f"\n  Saved in {p}")


if __name__ == "__main__":
    main()
