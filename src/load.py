"""讀取 data/raw，整理成回測用的寬表（列＝交易日，欄＝股票代號）。"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return np.nan


def roc(s):
    y, m, d = str(s).split("/")
    return pd.Timestamp(int(y) + 1911, int(m), int(d))


def load_events():
    ev = pd.read_csv(C.EVENTS_CSV, dtype={"stock_id": str, "etf": str},
                     parse_dates=["announce_date", "effective_date", "last_forced_date"])
    return ev[ev.status.isin(["verified", "single_source"])]


def load_calendar():
    return pd.DatetimeIndex(pd.read_csv(C.PROCESSED / "calendar.csv", parse_dates=["date"]).date)


def load_index(cal):
    """加權指數開收盤（價格指數）與報酬指數收盤（含息）。"""
    rows = [(roc(r[0]), _num(r[1]), _num(r[4]))
            for f in (C.RAW / "twse").glob("taiex_*.json") for r in _json(f).get("data", [])]
    px = pd.DataFrame(rows, columns=["date", "open", "close"]).drop_duplicates("date").set_index("date")
    tej = pd.read_csv(C.RAW / "index_close_tej.zip", dtype=str, encoding="utf-8-sig")
    tej.columns = ["id", "name", "date", "close"]
    t = tej[tej.id == "Y9997"]
    tr = pd.Series(t.close.astype(float).values, index=pd.to_datetime(t.date, format="%Y%m%d"))
    new = {roc(r[0]): _num(r[1]) for f in (C.RAW / "twse").glob("tr_*.json") for r in _json(f)["data"]}
    tr = pd.concat([tr, pd.Series(new)])
    px["tr"] = tr[~tr.index.duplicated(keep="last")]
    return px.reindex(cal[cal >= pd.Timestamp("2014-11-03")])


def load_prices(cal):
    """未還原開高低收、成交金額。沒有成交的日子（價格為 0 或缺列）為 NaN。"""
    frames = []
    for f in (C.RAW / "finmind/price").glob("*.json"):
        frames.append(pd.DataFrame(_json(f)["data"]))
    d = pd.concat(frames)
    d["date"] = pd.to_datetime(d.date)
    d = d.drop_duplicates(["date", "stock_id"], keep="last")
    out = {k: d.pivot(index="date", columns="stock_id", values=c).reindex(cal[cal >= pd.Timestamp("2014-09-01")]).astype(float)
           for k, c in dict(open="open", high="max", low="min", close="close", money="Trading_money").items()}
    for k in ("open", "high", "low", "close"):
        out[k] = out[k].where(out[k] > 0)
    out["money"] = out["money"].fillna(0.0)
    return out


def load_actions():
    """公司行動：參考價 ÷ 前收盤價。還原報酬 = 收盤 ÷（前收盤 × factor）− 1。"""
    rows = []
    for f in (C.RAW / "finmind/dividend").glob("*.json"):
        rows += [(r["date"], r["stock_id"], r["reference_price"] / r["before_price"]) for r in _json(f)["data"] if r["before_price"] > 0]
    for f in (C.RAW / "finmind/reduction").glob("*.json"):
        rows += [(r["date"], r["stock_id"], r["PostReductionReferencePrice"] / r["ClosingPriceonTheLastTradingDay"]) for r in _json(f)["data"]]
    f = C.RAW / "finmind/TaiwanStockSplitPrice.json"
    if f.exists():
        rows += [(r["date"], r["stock_id"], r["after_price"] / r["before_price"]) for r in _json(f)["data"]]
    d = pd.DataFrame(rows, columns=["date", "stock_id", "factor"])
    d["date"] = pd.to_datetime(d.date)
    return d.groupby(["date", "stock_id"]).factor.prod().unstack()


def adjusted_returns(close, actions):
    """還原日報酬。停牌日為 NaN；復牌日的報酬為跨越停牌期間的報酬。"""
    f = actions.reindex(index=close.index, columns=close.columns).fillna(1.0)
    cumf = f.cumprod()                               # 累積調整係數
    adj = close / cumf                               # 還原價（以最早一天為基準）
    return adj / adj.ffill().shift() - 1, cumf


def tick(p):
    for bound, t in ((10, .01), (50, .05), (100, .1), (500, .5), (1000, 1)):
        if p < bound:
            return t
    return 5


def rule_limits(ref):
    """依 10% 漲跌幅與升降單位計算漲跌停價（2015-06-01 起適用）。"""
    up, dn = ref * 1.1, ref * 0.9
    tu, td = tick(up), tick(dn)
    return round(math.floor(up / tu + 1e-6) * tu, 2), round(math.ceil(dn / td - 1e-6) * td, 2)


def load_official_limits(cal):
    """官方漲跌停價 {(日期, 代號): (漲停, 跌停)}。櫃買檔案提供的是「次日」價格。"""
    out = {}
    for f in (C.RAW / "twse/limit").glob("*.json"):
        d = pd.Timestamp(f.stem)
        for r in _json(f).get("data", []):
            out[d, r[0]] = (_num(r[2]), _num(r[4]))
    for f in (C.RAW / "tpex").glob("*.json"):
        i = cal.get_loc(pd.Timestamp(f.stem)) + 1
        if i < len(cal):
            for t in _json(f).get("tables", []):
                for r in t.get("data", []):
                    out[cal[i], r[0]] = (_num(r[-2]), _num(r[-1]))
    return out


def load_all():
    cal = load_calendar()
    px = load_prices(cal)
    ret, cumf = adjusted_returns(px["close"], load_actions())
    return dict(cal=px["close"].index, px=px, ret=ret, cumf=cumf, index=load_index(cal), limits=load_official_limits(cal))
