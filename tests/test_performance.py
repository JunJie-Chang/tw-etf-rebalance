"""帳戶績效指標的檢查。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "src")]
from performance import metrics


def test_metrics_by_hand():
    d = pd.date_range("2024-01-01", periods=252)
    pnl = pd.Series(0.0, index=d)
    pnl.iloc[[0, 1, 2]] = [10.0, -30.0, 5.0]                       # 額度 100：累積 +10%、−20%、−15%
    t = pd.DataFrame(dict(status=["ok"], size_=[50.0], stock_ret=[0.1], entry_date=[d[0]], exit_date=[d[2]]))
    m = metrics(pnl, t, d[0], d[-1], capital=100)
    assert np.isclose(m["年化報酬"], -0.15) and np.isclose(m["最大回撤"], 0.30)
    assert np.isclose(m["年週轉率雙邊"], (50 + 55) / 100) and np.isclose(m["持有天數比例"], 3 / 252)
