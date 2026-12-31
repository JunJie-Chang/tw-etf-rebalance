"""解析其他指數的審核公告，建立 data/overlap.csv（SPEC 4.5）。執行：python src/overlap.py"""
import re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from events import DATE, NOTICES, read_text, to_date

CODE = r"(?<!\d)([1-9]\d{3})(?!\d|年|[.%])"


def changes(s):
    """公告中每一段「納入…刪除…」的代號。回傳 [(side, code)]；解析不到回傳 None。"""
    s = re.sub(r"[（(]\d+[）)]", "", re.sub(r"\s+", "", s))
    m = re.search(r"納入(?:名單)?[:：](.*?)刪除(?:名單)?[:：](.*?)(?:\*註|註[:：]|候補|如欲|$)", s)
    if not m:
        return None
    return [(side, c) for side, part in (("add", m[1]), ("del", m[2])) for c in re.findall(CODE, part)]


def build():
    ix = pd.read_csv(NOTICES / "index.csv", header=None, names=["date", "title", "id", "kind"], dtype=str).set_index("id")
    rows, failed = [], []
    for f in sorted((C.RAW / "tip_other").iterdir()):
        s = re.sub(r"\s+", "", read_text(f))
        c, d = changes(s), re.search(DATE, s)
        if c is None or not d:
            failed.append(f.name)
            continue
        name = re.sub(r"\s", "", re.sub(r".*「(.*?)」.*", r"\1", ix.title[f.stem]))
        rows += [dict(index_name=name, announce_date=to_date(*d.groups()), side=a, stock_id=b, notice_id=f.stem) for a, b in c]
    # 臺灣高股息指數（0056）與 0050 同一份公告
    for f in sorted(NOTICES.glob("*.*")):
        if f.stem == "index" or "合編之" not in ix.title.get(f.stem, ""):
            continue
        s = re.sub(r"\s+", "", read_text(f))
        m = re.search(r"[一二三四五六]、臺灣高股息指數(.*)$", s)
        if m and (c := changes(m[1])):
            rows += [dict(index_name="臺灣高股息指數", announce_date=to_date(*re.search(DATE, s).groups()), side=a, stock_id=b, notice_id=f.stem) for a, b in c]
    d = pd.DataFrame(rows).sort_values(["announce_date", "index_name"])
    d.to_csv(C.ROOT / "data" / "overlap.csv", index=False, encoding="utf-8-sig")
    return d, failed


if __name__ == "__main__":
    d, failed = build()
    print("列數", len(d), "公告", d.notice_id.nunique(), "無法解析", len(failed), failed[:30])
    print(d.groupby("index_name").size().sort_values(ascending=False).head(12))
