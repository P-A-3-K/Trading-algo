"""AI model on a synthetic dataset with a planted, persistent signal."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from quantlab import ai_model as M


def synthetic(n_days=900, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2025-12-31", periods=n_days)          # spans A (to 2024) and B (2025+)
    rows = []
    for t in ("AAA", "BBB"):
        for d in days:
            for k in range(4):
                signal = rng.normal()
                noise = rng.normal(size=3)
                p_up = 1 / (1 + np.exp(-0.6 * signal))                 # the planted effect
                r = rng.random()
                outcome = "up" if r < p_up * 0.7 else ("down" if r < 0.7 else ("timeout" if r < 0.97 else "unclear"))
                rows.append({"ticker": t, "time": (d + pd.Timedelta(hours=10 + k)).tz_localize("America/New_York"),
                             "signal": signal, "noise1": noise[0], "noise2": noise[1], "noise3": noise[2],
                             "outcome": outcome, "result": rng.normal(0, 0.3) if outcome == "timeout" else
                             (1.0 if outcome == "up" else -1.0), "step_bp": 30.0})
    return pd.DataFrame(rows)


def test_model_finds_signal_and_is_calibrated():
    D = M.prepare(synthetic())
    models, cols = M.fit_models(D)
    B = D[D.period == "B"]
    assert len(B) > 500
    for name, model in models.items():
        q = M.quality(B, M.predict(model, B, cols))
        assert q["accuracy %"] > 55, name
        cal = M.calibration(B, M.predict(model, B, cols))
        assert (cal["avg said %"] - cal["up came first %"]).abs().max() < 12
    w = M.logistic_weights(models["logistic"], cols)
    assert w.index[0] == "signal" and w.iloc[0] > 0


def test_trade_test_rules():
    D = M.prepare(synthetic(600))
    D = D[D.period == "A"].head(8).copy()
    assert len(D) == 8
    D["outcome"] = ["up", "down", "timeout", "unclear", "up", "up", "down", "down"]
    D["result"] = [1, -1, 0.5, 0, 1, 1, -1, -1]
    p = np.array([0.7, 0.7, 0.7, 0.7, 0.3, 0.5, 0.3, 0.5])
    t = M.trade_test(D, p, cost_bp=3.0, one_per_day=False)
    row = t.loc[">= 52%"]
    # longs: +1, -1, +0.5, -1 (unclear); shorts: -1 (up came), +1 (down came); costs 0.1 R each
    assert row["trades"] == 6 and row["avg R"] == pytest.approx((1 - 1 + 0.5 - 1 - 1 + 1) / 6 - 0.1)
    one = M.trade_test(D, p, cost_bp=3.0, one_per_day=True).loc[">= 52%", "trades"]
    assert one <= row["trades"]


def test_report_runs():
    text = M.report(synthetic(400), cost_bp=1.5)
    assert "Calibration on B" in text and "Trading test on B" in text and "logistic" in text
