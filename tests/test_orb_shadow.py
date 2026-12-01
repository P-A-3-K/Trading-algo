"""ORB shadow mode: train, log verdicts once per day, pair verdicts with real trades."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from quantlab import download as dl
from quantlab import orb_shadow as S


def market(days=160, seed=6, end="2026-03-31"):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(end=end, periods=days)
    times = pd.timedelta_range("09:30:00", "15:55:00", freq="5min")
    idx = (pd.DatetimeIndex(np.repeat(d.values, len(times))) + np.tile(times, len(d))).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0015, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": rng.integers(100, 1000, len(idx)).astype(float)}, index=idx)


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "DATA_DIR", tmp_path)
    from quantlab import ai_dataset as AD
    bars = {t: market(seed=i) for i, t in enumerate(["QQQ", "EWG", "GLD"])}
    data = {t: AD.build(b) for t, b in bars.items()}
    b = S.train(["QQQ", "EWG", "GLD"], loader=lambda t: bars[t], data_loader=lambda t: data[t],
                progress=lambda *_: None)
    return bars, b


def test_train_saves_a_model_without_side_or_volume(setup):
    _, b = setup
    assert S.model_path().exists() and 0 < b["cutoff"] < 1
    assert "side" not in b["cols"] and not any(c.startswith(("vp_", "with_vp_", "orb_rel_volume")) for c in b["cols"])


def test_today_logs_once_per_day(setup):
    bars, _ = setup
    when = pd.Timestamp("2026-03-31 11:00", tz="America/New_York")
    rows = S.today(when, loader=lambda t: bars[t], progress=lambda *_: None)
    assert len(rows) == 6 and set(rows.verdict) <= {"take", "skip"}
    assert rows.probability.astype(float).between(0, 1).all()
    again = S.today(when, loader=lambda t: bars[t], progress=lambda *_: None)
    assert len(again) == 0 and len(pd.read_csv(S.log_path())) == 6
    early = S.today(pd.Timestamp("2026-04-01 10:00", tz="America/New_York"), loader=lambda t: bars[t],
                    progress=lambda *_: None)
    assert len(early) == 0


def test_compare_pairs_trades_with_verdicts():
    log = pd.DataFrame({"date": ["2026-12-02"] * 2, "market": ["US100.cash"] * 2, "side": ["long", "short"],
                        "verdict": ["take", "skip"], "probability": [0.6, 0.4]})
    trips = pd.DataFrame({"symbol": ["US100.cash", "US100.cash", "XAUUSD"],
                          "side": ["long", "short", "long"],
                          "opened": pd.to_datetime(["2026-12-02 15:40", "2026-12-02 15:45", "2026-12-02 16:00"], utc=True),
                          "result bp": [20.0, -10.0, 5.0]})
    res = S.compare(log, trips)
    assert res.loc["take", "avg result bp"] == 20 and res.loc["skip", "avg result bp"] == -10
    assert res.loc["not logged", "trades"] == 1
