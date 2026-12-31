"""下載公開資料到 data/raw/（可續傳：檔案已存在就跳過；遇到限流立即停止）。

執行：python src/download.py finmind | official | market-twse | market-tpex | notices | placebo   [--limit N]
"""
import json, sys, time
from pathlib import Path
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

UA = {"User-Agent": "Mozilla/5.0"}
FM = "https://api.finmindtrade.com/api/v4/data"
TW = "https://www.twse.com.tw/rwd/zh"
OTC = "https://www.tpex.org.tw/www/zh-tw/afterTrading/otc"
START, END = "2014-09-01", "2026-12-30"
ETFS = ["0050", "006208", "00919"]


def fetch(path, url, params, pause):
    """下載一個 JSON。成功才寫檔；回傳是否真的發出請求。"""
    if path.exists():
        return False
    r = requests.get(url, params=params, headers=UA, timeout=40)
    if r.status_code != 200:
        sys.exit(f"STOP {path.name}: HTTP {r.status_code} {r.text[:150]}")
    j = r.json()
    ok = j.get("status") == 200 or str(j.get("stat", "")).lower() == "ok"
    if not ok:
        print("無資料", path.name, str(j.get("stat") or j.get("msg"))[:80], flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(j, ensure_ascii=False), encoding="utf8")
    time.sleep(pause)
    return True


def finmind_jobs(ev):
    ids = sorted(ev.stock_id.unique())
    span = dict(start_date=START, end_date=END)
    for sid in ids + ETFS:
        yield C.RAW / "finmind/price" / f"{sid}.json", FM, dict(dataset="TaiwanStockPrice", data_id=sid, **span)
    for sid in ids:
        yield C.RAW / "finmind/dividend" / f"{sid}.json", FM, dict(dataset="TaiwanStockDividendResult", data_id=sid, **span)
    for sid in ids:
        yield C.RAW / "finmind/reduction" / f"{sid}.json", FM, dict(dataset="TaiwanStockCapitalReductionReferencePrice", data_id=sid, **span)
    for name in ("TaiwanStockSplitPrice", "TaiwanStockParValueChange"):
        yield C.RAW / "finmind" / f"{name}.json", FM, dict(dataset=name, **span)


def official_jobs(ev, cal):
    for m in pd.period_range("2014-11", "2026-12", freq="M"):
        yield C.RAW / "twse" / f"taiex_{m:%Y%m}.json", f"{TW}/TAIEX/MI_5MINS_HIST", dict(date=f"{m:%Y%m}01", response="json")
    for m in ("202609", "202610", "202611", "202612"):
        yield C.RAW / "twse" / f"tr_{m}.json", f"{TW}/TAIEX/MFI94U", dict(date=f"{m}01", response="json")
    e = ev.drop_duplicates("event_id")
    for r in e.itertuples():
        a, l = cal.get_loc(r.announce_date), cal.get_loc(r.last_forced_date)
        d = cal[a]
        yield C.RAW / "twse/shares" / f"{d:%Y%m%d}.json", f"{TW}/fund/MI_QFIIS", dict(date=f"{d:%Y%m%d}", selectType="ALLBUT0999", response="json")
        for i in (a + 1, l, l + 1):          # 進場日、出場日、出場順延日的漲跌停價
            if i < len(cal):
                d = cal[i]
                yield C.RAW / "twse/limit" / f"{d:%Y%m%d}.json", f"{TW}/variation/TWT84U", dict(date=f"{d:%Y%m%d}", selectType="ALLBUT0999", response="json")
        if r.etf == "00919":                 # 櫃買每日行情：發行股數與「次日」漲跌停價
            for i in (a, l - 1, l):
                d = cal[i]
                yield C.RAW / "tpex" / f"{d:%Y%m%d}.json", OTC, dict(date=f"{d:%Y/%m/%d}", type="EW", response="json")


def placebo_jobs():
    span = dict(start_date=START, end_date=END)
    for sid in (C.PROCESSED / "placebo_need.txt").read_text().split():
        for sub, ds in (("price", "TaiwanStockPrice"), ("dividend", "TaiwanStockDividendResult"), ("reduction", "TaiwanStockCapitalReductionReferencePrice")):
            yield C.RAW / "finmind" / sub / f"{sid}.json", FM, dict(dataset=ds, data_id=sid, **span)


def market_jobs(ev, cal, site):
    """安慰劑用：各事件 [A-19, A] 的全市場行情（當日名單，含後來下市者）。00919 才需要櫃買。"""
    days = set()
    for r in ev.drop_duplicates("event_id").itertuples():
        a = cal.get_loc(r.announce_date)
        if site == "twse" or r.etf == "00919":
            days |= set(cal[a - 19:a + 1])
    for d in sorted(days):
        if site == "twse":
            yield C.RAW / "market/twse" / f"{d:%Y%m%d}.json", f"{TW}/afterTrading/MI_INDEX", dict(date=f"{d:%Y%m%d}", type="ALLBUT0999", response="json")
        else:
            yield C.RAW / "market/tpex" / f"{d:%Y%m%d}.json", OTC, dict(date=f"{d:%Y/%m/%d}", type="EW", response="json")


def other_notices(ev, cal, pause=20):
    """重疊事件用：各事件 [A-10, L] 內其他指數的審核公告。限流（非 200）就停。"""
    ix = pd.read_csv(C.RAW / "tip_notices/index.csv", header=None, names=["date", "title", "id", "kind"], parse_dates=["date"])
    ix = ix[(ix.kind == "定審結果") & ~ix.title.str.contains("精選高息|合編之")]
    ids = set()
    for r in ev.drop_duplicates("event_id").itertuples():
        a = cal.get_loc(r.announce_date)
        ids |= set(ix[(ix.date >= cal[a - 10]) & (ix.date <= r.last_forced_date)].id)
    out = C.RAW / "tip_other"
    out.mkdir(exist_ok=True)
    for i in sorted(ids):
        if list(out.glob(f"{i}.*")):
            continue
        r = requests.get(f"https://backend.taiwanindex.com.tw/api/downloadFile/TechnicalNotices/{i}/tw", headers=UA, timeout=40)
        if r.status_code != 200 or not r.content:
            sys.exit(f"STOP notice {i}: HTTP {r.status_code}")
        ext = {b"%PDF": "pdf", b"PK\x03\x04": "docx"}.get(r.content[:4], "doc")
        (out / f"{i}.{ext}").write_bytes(r.content)
        time.sleep(pause)
    print("其他指數公告", len(ids), "份完成", flush=True)


if __name__ == "__main__":
    ev = pd.read_csv(C.EVENTS_CSV, dtype={"stock_id": str, "etf": str}, parse_dates=["announce_date", "last_forced_date"])
    cal = pd.DatetimeIndex(pd.read_csv(C.PROCESSED / "calendar.csv", parse_dates=["date"]).date)
    if sys.argv[1] == "notices":
        other_notices(ev, cal)
        sys.exit()
    jobs = {"finmind": lambda: finmind_jobs(ev), "official": lambda: official_jobs(ev, cal),
            "placebo": placebo_jobs, "market-twse": lambda: market_jobs(ev, cal, "twse"), "market-tpex": lambda: market_jobs(ev, cal, "tpex")}[sys.argv[1]]()
    pause = 2 if sys.argv[1] in ("finmind", "placebo") else 4
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 10**9
    n = 0
    for path, url, params in jobs:
        n += fetch(path, url, params, pause)
        if n >= limit:
            break
    print("完成，本次請求數", n, flush=True)
