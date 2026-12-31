"""績效指標：把每筆交易攤成每日損益（市值計價），計算年化報酬、Sharpe、最大回撤與週轉率。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

DAYS = 252


def daily_pnl(data, trades):
    """每日淨損益（元）。股票與避險都從進場日開盤起買入持有；買方成本記在進場日，賣方成本記在出場日。"""
    px, idx, cum, cal = data["px"], data["index"], data["cumf"], data["cal"]
    out = pd.Series(0.0, index=cal)
    for r in trades[trades.status == "ok"].itertuples():
        d = cal[cal.get_loc(r.entry_date):cal.get_loc(r.exit_date) + 1]
        s, e = r.stock_id, d[0]
        close = px["close"][s].reindex(d).ffill()                                     # 停牌日沿用前一收盤價
        stock = close / r.entry_price * cum.at[e, s] / cum[s].reindex(d) - 1
        hedge = idx.close[e] / idx.open[e] * idx.tr.reindex(d) / idx.tr[e] - 1
        value = stock - hedge
        cost = pd.Series(0.0, index=d)
        cost.iloc[0] += C.FEE + C.SLIPPAGE + C.HEDGE_COST
        cost.iloc[-1] += (1 + stock.iloc[-1]) * (C.FEE + C.TAX + C.SLIPPAGE) + C.HEDGE_COST
        out[d] += r.size_ * (value.diff().fillna(value.iloc[0]) - cost)
    return out


def metrics(pnl, trades, start, end, capital=C.CAPITAL):
    """以固定額度為分母，不複利；沒有部位的日子報酬為 0，現金不計息。"""
    r = pnl[start:end] / capital
    years = len(r) / DAYS
    curve = r.cumsum()
    dd = curve - curve.cummax().clip(lower=0)
    ok = trades[trades.status == "ok"]
    traded = ok.size_.sum() + (ok.size_ * (1 + ok.stock_ret)).sum()
    held = pd.Series(False, index=r.index)
    for t in ok.itertuples():
        held[t.entry_date:t.exit_date] = True
    ann, vol = r.sum() / years, r.std() * np.sqrt(DAYS)
    return dict(年數=years, 年化報酬=ann, 年化波動=vol, Sharpe=ann / vol, 最大回撤=-dd.min(), 回撤低點=dd.idxmin().date(),
                報酬回撤比=ann / -dd.min(), 年週轉率雙邊=traded / capital / years, 持有天數比例=held.mean(), 累積報酬=r.sum())


def run(data, trades, groups, save):
    t = trades.rename(columns={"size": "size_"})
    cal, rows, curves = data["cal"], {}, {}
    for g, d in groups(t).items():
        if g == "00919一日":
            continue
        p = daily_pnl(data, d)
        check = (d.net * d.size_).sum()
        assert abs(p.sum() - check) < 1, (g, p.sum(), check)                          # 每日損益加總須等於逐筆損益
        a, b = d.entry_date.min(), cal[cal <= d.exit_date.max()][-1]
        rows[g], curves[g] = metrics(p, d, a, b), p[a:b]
        if g == "0050":
            cut = pd.Timestamp("2021-01-01")
            for n, x, s, e in (("0050 2015-2020", d[d.entry_date < cut], a, pd.Timestamp("2020-12-31")), ("0050 2021-2026", d[d.entry_date >= cut], cut, b)):
                rows[n] = metrics(p, x, s, e)
    save(pd.DataFrame(rows), "T16_performance")
    pd.DataFrame(curves).to_csv(C.ROOT / "output/tables/daily_pnl.csv", encoding="utf-8-sig", index_label="date")
    return curves


if __name__ == "__main__":
    import load, backtest as B
    from run_all import groups
    data, ev = load.load_all(), load.load_events()
    t = pd.concat([B.run_strategy(data, ev, e) for e in ("0050", "00919")], ignore_index=True)
    run(data, t, groups, lambda d, n: (d.to_csv(C.ROOT / f"output/tables/{n}.csv", encoding="utf-8-sig"), print(d.to_string())))
