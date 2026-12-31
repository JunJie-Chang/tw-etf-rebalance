"""把全市場每日行情整理成 data/processed/market.parquet：date, stock_id, close, money, shares, board。"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from load import _json, _num


def build():
    rows = []
    for f in (C.RAW / "market/twse").glob("*.json"):
        t = [t for t in _json(f)["tables"] if "每日收盤行情" in (t.get("title") or "")][0]
        rows += [(f.stem, r[0], _num(r[8]), _num(r[4]), None, "TSE") for r in t["data"]]
    for f in (C.RAW / "market/tpex").glob("*.json"):
        t = _json(f)["tables"][0]
        k = [x.strip() for x in t["fields"]].index("發行股數")
        rows += [(f.stem, r[0], _num(r[2]), _num(r[8]), _num(r[k]), "OTC") for r in t["data"]]
    d = pd.DataFrame(rows, columns=["date", "stock_id", "close", "money", "shares", "board"])
    d = d[d.stock_id.str.fullmatch(r"[1-9]\d{3}")]
    d["date"] = pd.to_datetime(d.date)
    for f in (C.RAW / "twse/shares").glob("*.json"):
        s = {r[0]: _num(r[3]) for r in _json(f)["data"]}
        m = (d.date == pd.Timestamp(f.stem)) & (d.board == "TSE")
        d.loc[m, "shares"] = d.loc[m, "stock_id"].map(s)
    d.to_parquet(C.PROCESSED / "market.parquet", index=False)
    return d


if __name__ == "__main__":
    d = build()
    print(d.shape, d.date.nunique(), d.groupby("board").stock_id.nunique().to_dict(), d.isna().mean().round(3).to_dict())
