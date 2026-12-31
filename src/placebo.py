"""安慰劑配對（SPEC 5.5）：每檔新增股配 3 檔同期未換股的股票，配對只用 A 日以前的資料。

價格來源：TEJ 還原價（在市股票，至 2026-09-17）；其餘（已下市或較新事件）用 FinMind 自行還原。
"""
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import load

TEJ = Path("/mnt/c/Users/user/Downloads/調整股價(日)-除權息調整 - 2026-09-17 202459.zip")
TEJ_END = pd.Timestamp("2026-09-17")
CAND = C.PROCESSED / "placebo_candidates.csv"


def tej_panel():
    """TEJ 還原開盤、收盤價寬表（快取）。"""
    f = {k: C.PROCESSED / f"tej_{k}.parquet" for k in ("open", "close")}
    if not f["open"].exists():
        z = zipfile.ZipFile(TEJ)
        d = pc.read_csv(z.open(z.namelist()[0]), convert_options=pc.ConvertOptions(
            include_columns=["公司簡稱", "年月日", "開盤價(元)", "收盤價(元)", "成交量(千股)"],
            column_types={"公司簡稱": pa.string(), "年月日": pa.string()})).to_pandas()
        d.columns = ["id", "date", "open", "close", "vol"]
        d = d[d.date >= "20141001"]
        d["date"] = pd.to_datetime(d.date, format="%Y%m%d")
        for k in f:
            d.pivot(index="date", columns="id", values=k).to_parquet(f[k])
    return {k: pd.read_parquet(v) for k, v in f.items()}


def candidates(ev, cal):
    """步驟一：依市值與 ADV20 取最接近的 30 檔（排除同期有已知換股者）。"""
    mk = pd.read_parquet(C.PROCESSED / "market.parquet")
    ov = pd.read_csv(C.ROOT / "data/overlap.csv", dtype={"stock_id": str}, parse_dates=["announce_date"])
    chg = pd.concat([ev[["announce_date", "stock_id"]], ov[["announce_date", "stock_id"]]])
    rows = []
    for eid, g in ev[ev.side == "add"].groupby("event_id", sort=False):
        A, L, etf = g.announce_date.iloc[0], g.last_forced_date.iloc[0], g.etf.iloc[0]
        a, l = cal.get_loc(A), cal.get_loc(L)
        w = mk[mk.date.isin(cal[a - 19:a + 1])]
        if etf == "0050":
            w = w[w.board == "TSE"]
        s = w[w.date == A].set_index("stock_id")
        s = s.assign(cap=s.close * s.shares, adv=w.groupby("stock_id").money.sum() / 20)
        s = s[(s.cap > 0) & (s.adv > 0)]
        x = np.log(s[["cap", "adv"]])
        lo, hi = cal[a - 60], cal[min(l + 20, len(cal) - 1)]
        bad = set(chg[(chg.announce_date >= lo) & (chg.announce_date <= hi)].stock_id)
        for sid in g.stock_id:
            if sid not in x.index:
                rows.append((eid, sid, None, np.nan))
                continue
            d = ((x - x.loc[sid]) ** 2).sum(axis=1).drop(labels=[i for i in x.index if i in bad or i == sid])
            rows += [(eid, sid, c, v) for c, v in d.nsmallest(30).items()]
    d = pd.DataFrame(rows, columns=["event_id", "stock_id", "control", "dist"])
    d.to_csv(CAND, index=False)
    return d


def needed_finmind(c, ev, cal, tej):
    """TEJ 沒有完整涵蓋 [A−61, L+20] 的候選股，需要另抓 FinMind。"""
    need = set()
    e = ev.drop_duplicates("event_id").set_index("event_id")
    for eid, g in c.groupby("event_id"):
        l = cal.get_loc(e.last_forced_date[eid])
        late = cal[min(l + 20, len(cal) - 1)] > TEJ_END
        need |= {x for x in g.control.dropna() if late or x not in tej["close"].columns}
    return sorted(need)


if __name__ == "__main__":
    cal, ev = load.load_calendar(), load.load_events()
    tej = tej_panel()
    c = candidates(ev, cal)
    n = needed_finmind(c, ev, cal, tej)
    have = {f.stem for f in (C.RAW / "finmind/price").glob("*.json")}
    (C.PROCESSED / "placebo_need.txt").write_text("\n".join(n))
    print("新增股", c.groupby(["event_id", "stock_id"]).ngroups, "候選不重複", c.control.nunique(), "需抓 FinMind", len(n), "尚未有", len(set(n) - have))
    print("找不到配對者", c[c.control.isna()].to_dict("records"))
    print(c.groupby(["event_id", "stock_id"]).dist.max().describe().round(3).to_dict())
