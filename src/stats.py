"""以事件為單位的統計。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def boot_ci(x, n=C.BOOT_N, seed=C.SEED):
    """事件平均的 bootstrap 95% 信賴區間。"""
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) < 2:
        return np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def summarize(t, value="net"):
    """逐筆與逐事件摘要。t 為 run_strategy 的輸出。"""
    ok = t[t.status == "ok"]
    ev = ok.groupby("event_id")[value].mean()
    lo, hi = boot_ci(ev)
    return dict(事件數=len(ev), 交易數=len(ok), 放棄比例=1 - len(ok) / len(t),
                毛報酬=ok.groupby("event_id").gross.mean().mean(), 淨報酬=ev.mean(), CI低=lo, CI高=hi,
                事件中位數=ev.median(), 事件勝率=(ev > 0).mean(), 事件最差=ev.min(),
                單筆平均=ok[value].mean(), 單筆中位數=ok[value].median(), 單筆勝率=(ok[value] > 0).mean(), 單筆最差=ok[value].min())
