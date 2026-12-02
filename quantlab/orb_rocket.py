"""MiniRocket on ORB: do short-term CHART SHAPES before 10:30 tell which ORB trades will work?

    python -m quantlab.orb_rocket                 # 11 ETFs (Alpaca 5m), the robot's ORB trades
    python -m quantlab.orb_rocket --cost 1.5

A sequence model, the way a video model reads frames: for every ORB trade (the robot's rules: 60m
range, target 1R, skip FOMC) it looks at the last 90 five-minute candles before the orders go out
at 10:30 New York (the previous session + today's range), as three lines:
  * the candle-to-candle move, turned so that "up" = the trade's direction, in units of the window's
    own typical move (a long and a short are read the same way: "momentum INTO my breakout?")
  * each candle's height (high - low) vs the window's average height
  * volume vs the window's average volume
MiniRocket (Dempster, Schmidt & Webb, 2021): 84 fixed pattern detectors (9 candles long) slid
along each line at several spacings; each feature = how often the pattern shows up. A ridge model
on top. No GPU, no training of the detectors, hard to overfit: one of the strongest methods for
classifying time series.
Fixed before testing (docs/RESEARCH_LOG.md, 2026-12-02): train on 2017-2024, judge on 2025-today
(as the AI filter was). Compared with a SIMPLE model on 8 plain numbers of the same window, so we
see whether the shapes add anything. Win = the trade made more than --cost bp (default 2).
Shown: ranking quality on 2025+ (AUC; 0.5 = coin flip; the AI filter reached ~0.54), and the edge
per trade when keeping the best 80% / 60% / 40% (cut-offs from the training years).
"""
import sys
from itertools import combinations

import numpy as np
import pandas as pd

from . import orb_narrative as N

A_START, B_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-01-01")
WINDOW = 90                              # 5-minute candles before the orders (78 = one session + 12)
KERNELS = np.array(list(combinations(range(9), 3)))          # 84 MiniRocket kernels: -1 x9, +3 at 3 spots
QUANTILES = (0.3, 0.7)                                        # biases per (kernel, spacing), from training
KEEP = (0.8, 0.6, 0.4)


def windows(bars: pd.DataFrame, T: pd.DataFrame) -> tuple:
    """(X [trades, 3, WINDOW], kept trade rows): the candles up to the end of each day's range."""
    ny = bars.index.tz_convert("America/New_York")
    m = (ny.hour * 60 + ny.minute).to_numpy()
    reg = (m >= 9 * 60 + 30) & (m < 16 * 60)
    b = bars[reg]
    mm = m[reg]
    day = pd.DatetimeIndex(ny[reg].date)
    end = np.flatnonzero(mm == 10 * 60 + 25)                  # the last range candle (10:25-10:30)
    pos = pd.Series(end, index=day[end])
    pos = pos[~pos.index.duplicated()]
    c = b["close"].to_numpy(float)
    hl = (b["high"] - b["low"]).to_numpy(float) / c
    v = b["volume"].to_numpy(float)
    ret = np.r_[0.0, np.diff(np.log(c))]
    X, rows = [], []
    for k, t in T.reset_index(drop=True).iterrows():
        p = pos.get(pd.Timestamp(t["day"]))
        if p is None or p + 1 < WINDOW:
            continue
        s = slice(p + 1 - WINDOW, p + 1)
        r = ret[s] * t["side"]
        sd = r.std()
        h, vv = hl[s], v[s]
        X.append([r / sd if sd > 0 else r, h / h.mean() if h.mean() > 0 else h, vv / vv.mean() if vv.mean() > 0 else vv])
        rows.append(k)
    return np.asarray(X, dtype=np.float32).reshape(-1, 3, WINDOW), T.reset_index(drop=True).loc[rows]


def dilations(length: int = WINDOW) -> list:
    top = max(1, (length - 18) // 8)                          # keep >= 18 positions per pattern
    return sorted(set(int(d) for d in np.unique(np.floor(2 ** np.linspace(0, np.log2(top), 6)))))


def _convolutions(x: np.ndarray, d: int):
    """For one line [n, L] and spacing d: every MiniRocket kernel's output [n, 84, L - 8d]."""
    L = x.shape[1] - 8 * d
    taps = np.stack([x[:, i * d: i * d + L] for i in range(9)], axis=1)     # [n, 9, L]
    total = taps.sum(axis=1, keepdims=True)
    return -total + 3 * taps[:, KERNELS].sum(axis=2)                       # [n, 84, L]


class MiniRocket:
    """MiniRocket features: share of positions where a pattern's output beats a bias (PPV)."""

    def fit(self, X: np.ndarray, sample: int = 512, seed: int = 0):
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(X), min(sample, len(X)), replace=False)
        self.biases = {}
        for ch in range(X.shape[1]):
            for d in dilations(X.shape[2]):
                conv = _convolutions(X[pick, ch], d)
                self.biases[ch, d] = np.quantile(conv.transpose(1, 0, 2).reshape(84, -1), QUANTILES, axis=1).T
        return self

    def transform(self, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        out = []
        for start in range(0, len(X), chunk):
            parts = []
            for (ch, d), b in self.biases.items():
                conv = _convolutions(X[start:start + chunk, ch], d)           # [n, 84, L]
                parts.append((conv[:, :, None, :] > b[None, :, :, None]).mean(axis=3).reshape(len(conv), -1))
            out.append(np.concatenate(parts, axis=1))
        return np.concatenate(out).astype(np.float32)


def simple_stats(X: np.ndarray) -> np.ndarray:
    """8 plain numbers of the same window: is a shape model better than these?"""
    r, h, v = X[:, 0], X[:, 1], X[:, 2]
    today, last = slice(WINDOW - 12, WINDOW), slice(WINDOW - 3, WINDOW)
    return np.column_stack([r[:, today].sum(1), r[:, last].sum(1), r.sum(1), h[:, today].mean(1),
                            h[:, last].mean(1), v[:, today].mean(1), v[:, last].mean(1),
                            np.abs(r[:, today]).mean(1)])


def evaluate(X: np.ndarray, T: pd.DataFrame, cost_bp: float = 2.0, markets=None) -> dict:
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    T = T.reset_index(drop=True).copy()
    d = pd.DatetimeIndex(T["day"])
    T["period"] = np.where(d >= B_START, "B", np.where(d >= A_START, "A", "-"))
    ok = (T["period"] != "-").to_numpy()
    X, T = X[ok], T[ok].reset_index(drop=True)
    y = (T["gross_bp"] > cost_bp).to_numpy()
    a = (T["period"] == "A").to_numpy()
    rocket = MiniRocket().fit(X[a])
    feats = {"MiniRocket (shapes)": rocket.transform(X), "simple (8 numbers)": simple_stats(X)}
    results = {}
    for name, F in feats.items():
        sc = StandardScaler().fit(F[a])
        model = RidgeClassifierCV(alphas=np.logspace(-1, 5, 13)).fit(sc.transform(F[a]), y[a])
        T[name] = model.decision_function(sc.transform(F))
        b = ~a & (T["ticker"].isin(markets).to_numpy() if markets else True)
        auc = roc_auc_score(y[b], T.loc[b, name]) if len(set(y[b])) == 2 else np.nan
        rows = []
        for per in ("A", "B"):
            P = T[T.period == per]
            if markets:
                P = P[P.ticker.isin(markets)]
            for k in (1.0,) + KEEP:
                cut = np.quantile(T.loc[a, name], 1 - k) if k < 1 else -np.inf
                kept = P[P[name] >= cut]
                rows.append({"period": per, "keep": "all trades" if k == 1 else f"best {k:.0%}",
                             "trades": len(kept), "win %": (kept.gross_bp > 0).mean() * 100,
                             "edge bp": kept.gross_bp.mean(),
                             "+/-": 1.96 * kept.gross_bp.std() / np.sqrt(len(kept)) if len(kept) > 1 else np.nan})
        results[name] = {"auc_B": auc, "table": pd.DataFrame(rows).set_index(["period", "keep"])}
    return results


def show(results: dict, title: str) -> str:
    out = [title]
    if not results:
        return title
    for name, r in results.items():
        t = r["table"].copy().astype(object)
        for c in r["table"].columns:
            f = "{:,.0f}" if c == "trades" else ("{:+.2f}" if c == "edge bp" else "{:.1f}")
            t[c] = [("" if v != v else f.format(v)) for v in r["table"][c]]
        out += [f"\n=== {name} === (2025+ ranking quality, AUC {r['auc_B']:.3f}; 0.5 = coin flip)", t.to_string()]
    return "\n".join(out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cost = 2.0
    if "--cost" in args:
        i = args.index("--cost"); cost = float(args[i + 1]); args = args[:i] + args[i + 2:]
    from .intraday_edges import load_alpaca
    Xs, Ts = [], []
    for t in [a.upper() for a in args] or N.ETFS:
        try:
            bars = load_alpaca(t)
            X, T = windows(bars, N.trades(bars))
        except Exception as e:
            print(f"  skip {t}: {str(e).splitlines()[0][:100]}")
            continue
        T.insert(0, "ticker", t)
        Xs.append(X)
        Ts.append(T)
        print(f"  {t:5s} {len(T):5,d} trades with a full 90-candle window", flush=True)
    if not Xs:
        return
    X, T = np.concatenate(Xs), pd.concat(Ts, ignore_index=True)
    print("\nBuilding MiniRocket features and training (a few minutes)...", flush=True)
    head = (f"Robot's ORB trades; win = more than {cost:g} bp. Trained on 2017-24, judged on 2025+. "
            "Edge per trade in bp, before costs; +/- = rough 95% range.")
    print("\n" + head)
    print("\n" + show(evaluate(X, T, cost), "ALL 11 MARKETS"))
    ours = [t for t in N.PORTFOLIO if t in set(T.ticker)]
    if ours and len(ours) < T.ticker.nunique():
        print("\n" + show(evaluate(X, T, cost, markets=ours), "OUR 3 MARKETS (EWG, QQQ, GLD), same models"))


if __name__ == "__main__":
    main()
