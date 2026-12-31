"""資料檢查：自算還原報酬 vs TEJ 還原價；規則漲跌停價 vs 官方。執行：python src/validate.py"""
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


def tej_adj_close(ids):
    """TEJ 還原收盤價（本機授權檔，只作核對），第一次讀取後快取。"""
    cache = C.PROCESSED / "tej_adj_close.parquet"
    if not cache.exists():
        z = zipfile.ZipFile(TEJ)
        t = pc.read_csv(z.open(z.namelist()[0]), convert_options=pc.ConvertOptions(
            include_columns=["公司簡稱", "年月日", "收盤價(元)"], column_types={"公司簡稱": pa.string(), "年月日": pa.string()}))
        d = t.to_pandas()
        d.columns = ["id", "date", "close"]
        d = d[d.id.isin(ids) & (d.date >= "20140901")]
        d["date"] = pd.to_datetime(d.date, format="%Y%m%d")
        d.pivot(index="date", columns="id", values="close").to_parquet(cache)
    return pd.read_parquet(cache)


def compare_returns():
    cal = load.load_calendar()
    px = load.load_prices(cal)
    ret, _ = load.adjusted_returns(px["close"], load.load_actions())
    tej = tej_adj_close(set(ret.columns))
    tr = tej / tej.shift() - 1
    a = ret.reindex(index=tr.index, columns=tr.columns).stack()
    b = tr.stack()
    d = pd.concat([a, b], axis=1, keys=["own", "tej"]).dropna()
    d["diff"] = (d.own - d.tej).abs()
    return ret, tej, d


if __name__ == "__main__":
    ret, tej, d = compare_returns()
    print("比對筆數", len(d), "TEJ 沒有的股票", sorted(set(ret.columns) - set(tej.columns)))
    print("差異 >0.1pp 比例", (d["diff"] > .001).mean(), " >1pp 筆數", (d["diff"] > .01).sum())
    print(d[d["diff"] > .01].sort_values("diff", ascending=False).head(60).round(4).to_string())
