"""Robot dashboard on a made-up MT5 account (no terminal needed)."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from quantlab import fills as F
from quantlab import robots as R

# Broker clock = New York + 7 h. 2026-12-02 16:35 server = 09:35 NY = 15:35 Prague (winter).
def srv(s):
    return int(pd.Timestamp(s).tz_localize("UTC").timestamp())


def deal(order, pos, typ, entry, price, t, profit=0.0, magic=7_700_123, symbol="US100.cash", reason=3):
    return NS(order=order, position_id=pos, type=typ, entry=entry, price=price, reason=reason, magic=magic,
              symbol=symbol, time=srv(t), volume=1.0, profit=profit, commission=0.0, fee=0.0, swap=0.0)


def account(balance, equity):
    return NS(balance=balance, equity=equity, company="FTMO S.R.O.", server="FTMO-Demo", currency="EUR", trade_mode=0)


def history():
    orders = [NS(ticket=1, type=4, price_open=20000.0, sl=19900.0, tp=20100.0), NS(ticket=2, type=1, price_open=0.0, sl=0, tp=0),
              NS(ticket=3, type=4, price_open=20000.0, sl=19900.0, tp=20100.0), NS(ticket=4, type=1, price_open=0.0, sl=0, tp=0)]
    deals = [
        NS(order=0, position_id=0, type=R.DEAL_BALANCE, entry=0, price=0, reason=0, magic=0, symbol="",
           time=srv("2026-11-30 10:00"), volume=0, profit=80_000.0, commission=0.0, fee=0.0, swap=0.0),
        deal(1, 10, F.DEAL_BUY, F.ENTRY_IN, 20002.0, "2026-12-01 17:35"),
        deal(2, 10, F.DEAL_SELL, F.ENTRY_OUT, 19898.0, "2026-12-01 19:00", profit=-800.0, reason=4),
        deal(3, 11, F.DEAL_BUY, F.ENTRY_IN, 20000.0, "2026-12-02 17:35"),
        deal(4, 11, F.DEAL_SELL, F.ENTRY_OUT, 20100.0, "2026-12-02 18:10", profit=800.0, reason=5),
    ]
    return orders, deals


def test_server_clock_to_utc():
    t = R.server_to_utc([srv("2026-12-02 16:35")])
    assert t[0] == pd.Timestamp("2026-12-02 14:35", tz="UTC")              # 09:35 New York
    assert R.server_to_utc([srv("2026-07-02 16:35")])[0] == pd.Timestamp("2026-07-02 13:35", tz="UTC")


def test_snapshot_limits_costs_and_days():
    orders, deals = history()
    pos = [NS(symbol="GER40.cash", type=1, volume=2.0, price_open=24000.0, price_current=23990.0, sl=24100.0, tp=23900.0,
              profit=-150.0, swap=0.0, magic=7_700_200, time=srv("2026-12-03 16:31")),
           NS(symbol="EURUSD", type=0, volume=1.0, price_open=1.1, price_current=1.1, sl=0, tp=0, profit=5.0, swap=0.0,
              magic=1, time=srv("2026-12-03 10:00"))]
    now = pd.Timestamp("2026-12-03 15:00", tz="UTC")                   # 16:00 Prague
    s = R.build(account(80_000.0, 79_850.0), deals, orders, pos, now=now, half_spreads={"US100.cash": 0.25},
                notional=lambda *a: 20_000.0, shadow_log=None)
    a = s["account"]
    assert a["start"] == 80_000.0 and a["day_balance"] == 80_000.0 and a["today"] == pytest.approx(-150.0)
    fl = {f["key"]: f for f in s["limits"]["floors"]}
    assert fl["ftmo_max"]["level"] == 72_000.0 and fl["ftmo_max"]["room"] == pytest.approx(7_850.0)
    assert fl["ftmo_daily"]["level"] == 76_000.0 and not fl["ftmo_daily"]["hit"]
    assert fl["cushion"]["level"] == 76_800.0
    assert [p["symbol"] for p in s["positions"]] == ["GER40.cash"]       # someone else's trade left out
    assert [d["day"] for d in s["days"]] == ["2026-12-02", "2026-12-01"] and s["days"][1]["pl"] == -800.0
    assert len(s["trades"]) == 2 and s["trades"][0]["exit by"] == "take profit"
    assert s["trades"][0]["opened"] == int(pd.Timestamp("2026-12-02 15:35", tz="UTC").timestamp())
    v = s["verdict"]                                                   # 0.5 spread + 1 bp entry slip + exit slips
    assert v["trades"] == 2 and v["cost"] == pytest.approx(s["costs"][0]["cost per trip bp"], abs=1e-3) and "rough" in v["sure"]
    assert [c["balance"] for c in s["curve"][:2]] == [80_000.0, 79_200.0] and s["curve"][-1]["equity"] == 79_850.0
    json.dumps(s, allow_nan=False)                                     # valid JSON for the page


def test_daily_floor_uses_balance_at_prague_midnight():
    orders, deals = history()
    now = pd.Timestamp("2026-12-02 18:00", tz="UTC")                   # after the +800 trade that day
    s = R.build(account(80_000.0, 80_000.0), deals, orders, [], now=now, start=100_000.0)
    assert s["account"]["day_balance"] == 79_200.0
    fl = {f["key"]: f for f in s["limits"]["floors"]}
    assert fl["ftmo_daily"]["level"] == 79_200.0 - 5_000.0 and fl["ftmo_max"]["level"] == 90_000.0
    assert fl["ftmo_max"]["hit"]                                       # 80k equity is below a 100k start's floor


@pytest.mark.parametrize("cost,trades,key", [(1.5, 10, "buy"), (2.0, 200, "buy"), (2.3, 50, "careful"),
                                             (3.1, 130, "no"), (None, 0, "wait")])
def test_cost_rule(cost, trades, key):
    assert R.cost_verdict(cost, trades)["key"] == key


def test_shadow_part_pairs_verdicts_with_trades():
    orders, deals = history()
    log = pd.DataFrame({"date": ["2026-12-01", "2026-12-02"], "market": ["US100.cash"] * 2, "side": ["long"] * 2,
                        "probability": [0.4, 0.6], "verdict": ["skip", "take"]})
    s = R.build(account(80_000.0, 80_000.0), deals, orders, [], now=pd.Timestamp("2026-12-03", tz="UTC"), shadow_log=log)
    sh = s["shadow"]
    assert sh["date"] == "2026-12-02" and sh["paired"] == 2
    comp = {c["verdict"]: c for c in sh["compare"]}
    assert comp["take"]["avg result bp"] > 0 > comp["skip"]["avg result bp"]


def test_page_and_api_routes(monkeypatch):
    from tests.test_app import get
    from quantlab import app
    import threading
    monkeypatch.setattr(R, "snapshot", lambda start=None, days=90: {"connected": False, "reason": "no MT5", "start": start,
                                                                    "shadow": R.shadow_part(None, None)})
    srv = app.make_server(port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        code, html = get(base + "/robots")
        assert code == 200 and "Room before each limit" in html
        code, body = get(base + "/api/robots?start=100000")
        assert code == 200 and json.loads(body)["start"] == 100000.0
        assert get(base + "/api/robots?start=-5")[0] == 400
    finally:
        srv.shutdown(); srv.server_close()
