import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backtest as B
import config as C
from event_study import event_average
from load import adjusted_returns, rule_limits


def fake(n=60, sids=("1111", "2222")):
    cal = pd.bdate_range("2020-01-01", periods=n)
    flat = pd.DataFrame(100.0, index=cal, columns=sids)
    px = dict(open=flat.copy(), high=flat.copy(), low=flat.copy(), close=flat.copy(), money=flat * 1e7)
    ret, cumf = adjusted_returns(px["close"], pd.DataFrame(index=cal, columns=sids, dtype=float))
    idx = pd.DataFrame(dict(open=1.0, close=1.0, tr=1.0), index=cal)
    ev = pd.DataFrame(dict(event_id="e", etf="0050", stock_id=list(sids), side="add", announce_date=cal[30],
                           last_forced_date=cal[40], transition_days=np.nan))
    return dict(cal=cal, px=px, ret=ret, cumf=cumf, index=idx, limits={}), ev


def test_cost():
    """SPEC 測試 2：同價進出、無滑價、無避險成本 → −0.585%。"""
    assert B.net_return(0.0, 0.0, slip=0, hedge_cost=0)["net"] == pytest.approx(-0.00585)


def test_no_lookahead():
    """SPEC 測試 3：A 日之後的價量隨機化，標的與部位不變。"""
    data, ev = fake()
    t0 = B.run_strategy(data, ev, "0050")
    rng = np.random.default_rng(C.SEED)
    for k in data["px"]:
        data["px"][k].iloc[31:] *= rng.uniform(.95, 1.05, data["px"][k].iloc[31:].shape)
    t1 = B.run_strategy(data, ev, "0050")
    pd.testing.assert_frame_equal(t0[["stock_id", "size", "adv20"]], t1[["stock_id", "size", "adv20"]])


def test_limit_up_not_filled():
    """SPEC 測試 4：開盤漲停不成交，另一檔照常。"""
    data, ev = fake()
    data["px"]["open"].iloc[31, 0] = 110.0
    t = B.run_strategy(data, ev, "0050")
    assert list(t.status) == ["開盤漲停", "ok"]


def test_limit_down_and_halt_delay():
    data, ev = fake()
    data["px"]["close"].iloc[40, 0] = 90.0           # L 收盤跌停 → 順延一天
    data["px"]["close"].iloc[40, 1] = np.nan         # L 停牌 → 順延一天
    t = B.run_strategy(data, ev, "0050")
    assert list(t.delay) == [1, 1]


def test_ex_dividend():
    """SPEC 測試 5：除息 5 元、收盤等於參考價 → 還原報酬為 0；回測毛報酬也為 0。"""
    data, ev = fake()
    for k in ("open", "close"):
        data["px"][k].iloc[35:, 0] = 95.0
    act = pd.DataFrame({"1111": {data["cal"][35]: .95}})
    data["ret"], data["cumf"] = adjusted_returns(data["px"]["close"], act)
    assert data["ret"]["1111"].abs().max() < 1e-12
    assert B.run_strategy(data, ev, "0050").gross.abs().max() < 1e-12


def test_event_weighting():
    """SPEC 測試 6：1 檔 +10% 與 4 檔 0% 的兩事件，平均為 5%，不是 2%。"""
    d = pd.DataFrame(dict(event_id=["a"] + ["b"] * 4, r=[.1, 0, 0, 0, 0]))
    assert event_average(d, "r") == pytest.approx(.05)


def test_rule_limits():
    assert rule_limits(100) == (110, 90)
    assert rule_limits(77.05) == (84.7, 69.4)        # 個股 50–100 元升降單位 0.1
