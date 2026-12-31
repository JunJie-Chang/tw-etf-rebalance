"""交易模擬（SPEC 第 6 節）。規則固定，不最佳化。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from load import rule_limits


def limits(data, day, sid):
    """優先用官方漲跌停價；沒有才以前收盤（經公司行動調整）按規則計算。"""
    if (day, sid) in data["limits"]:
        return data["limits"][day, sid]
    close, cumf = data["px"]["close"][sid], data["cumf"][sid]
    prev = (close / cumf).loc[:day].iloc[:-1].dropna()
    return rule_limits(prev.iloc[-1] * cumf[day]) if len(prev) else (np.inf, -np.inf)


def position_size(data, sid, A, n, capital):
    """單檔部位 = min(資金上限/檔數, 1% × ADV20)。只用 A 日（含）以前的資料。"""
    adv = data["px"]["money"][sid].loc[:A].iloc[-C.ADV_DAYS:].mean()
    return min(capital / n, C.MAX_ADV_SHARE * adv), adv


def index_return(index, entry, exit_):
    """進場日用加權指數開盤到收盤，之後用報酬指數。"""
    day0 = index.close[entry] / index.open[entry]
    return day0 * index.tr[exit_] / index.tr[entry] - 1


def net_return(gross_stock, hedge, slip=C.SLIPPAGE, hedge_cost=C.HEDGE_COST):
    """做多股票、放空等額大盤。回傳各項成本與毛、淨報酬（分母＝進場金額）。"""
    x = 1 + gross_stock
    cost = dict(fee=C.FEE * (1 + x), tax=C.TAX * x, slip=slip * (1 + x), hedge_cost=hedge_cost * 2)
    gross = gross_stock - hedge
    return dict(gross=gross, **cost, net=gross - sum(cost.values()))


def simulate(data, stocks, entry_i, exit_i, A, capital=C.CAPITAL, slip=C.SLIPPAGE):
    """一次事件的所有交易。entry_i / exit_i 為交易日位置；回傳每檔一列（含未成交原因）。"""
    cal, px, out = data["cal"], data["px"], []
    for sid in stocks:
        size, adv = position_size(data, sid, A, len(stocks), capital)
        row = dict(stock_id=sid, size=size, adv20=adv, status="ok", entry_date=cal[entry_i])
        out.append(row)
        p0 = px["open"].at[cal[entry_i], sid]
        if np.isnan(p0):
            row["status"] = "進場日停牌"
            continue
        up, _ = limits(data, cal[entry_i], sid)
        row.update(entry_price=p0, limit_up=up)
        if p0 >= up - 1e-9:
            row["status"] = "開盤漲停"
            continue
        j = exit_i
        while j < len(cal):                          # 跌停或停牌就順延
            p1 = px["close"].at[cal[j], sid]
            if not np.isnan(p1) and p1 > limits(data, cal[j], sid)[1] + 1e-9:
                break
            j += 1
        if j >= len(cal):
            row["status"] = "資料期內無法出場"
            continue
        e, x = cal[entry_i], cal[j]
        stock = p1 / p0 * data["cumf"].at[e, sid] / data["cumf"].at[x, sid] - 1
        row.update(exit_date=x, exit_price=p1, delay=j - exit_i, stock_ret=stock,
                   hedge_ret=index_return(data["index"], e, x))
        row.update(net_return(stock, row["hedge_ret"], slip))
    return out


def run_strategy(data, events, etf, side="add", exit_shift=0, **kw):
    """S1（0050）／S2（00919）：A+1 開盤進，L 收盤出。"""
    out, cal = [], data["cal"]
    ev = events[(events.etf == etf) & (events.side == side)]
    for eid, g in ev.groupby("event_id", sort=False):
        a, l = cal.get_loc(g.announce_date.iloc[0]), cal.get_loc(g.last_forced_date.iloc[0])
        for r in simulate(data, list(g.stock_id), a + 1, l + exit_shift, g.announce_date.iloc[0], **kw):
            out.append(dict(event_id=eid, etf=etf, announce_date=g.announce_date.iloc[0],
                            transition_days=g.transition_days.iloc[0], **r))
    return pd.DataFrame(out)
