"""把指數公司的官方公告（data/raw/tip_notices）解析成 data/events.csv。

一列 = 一次事件的一檔股票。查不到的欄位留空，不猜。
執行：python src/events.py
"""
import csv, html, json, re, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

NOTICES = C.RAW / "tip_notices"
URL = "https://backend.taiwanindex.com.tw/api/downloadFile/TechnicalNotices/{}/tw"


def read_text(path):
    """公告有三種格式：PDF、舊版 Word（.doc，文字為 UTF-16）、.docx。"""
    if path.suffix == ".pdf":
        return subprocess.run(["pdftotext", "-layout", str(path), "-"],
                              capture_output=True, text=True, check=True).stdout
    if path.suffix == ".docx":
        xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
        return html.unescape(re.sub(r"<[^>]+>", "", xml.replace("</w:p>", "\n")))
    raw, out = path.read_bytes(), ""
    for offset in (0, 1):
        s = raw[offset:].decode("utf-16le", "ignore")
        for m in re.finditer(r"[\u3000-\u9fff\uff00-\uffef\x20-\x7e\r\n\t\x07]{80,}", s):
            if "納入" in m[0]:
                out += m[0].replace("\r", "\n").replace("\x07", " ") + "\n"
    return out


def to_date(y, m, d):
    y = int(y)
    return pd.Timestamp(y + 1911 if y < 1911 else y, int(m), int(d))


DATE = r"(\d{3,4})年(\d{1,2})月(\d{1,2})日"


def parse_notice(etf, text):
    """回傳 公告日、生效日、公告所寫的收盤生效日、過渡期天數、[(side, 代號, 名稱, 自由流通係數)]。"""
    s = re.sub(r"\s+", "", text)
    announce = to_date(*re.search(DATE, s).groups())
    m = re.search(r"亦即自" + DATE, s) or re.search(r"將?自" + DATE + r"[^。]{0,8}起生效", s)
    effective = to_date(*m.groups())
    m = re.search(DATE + r"[（(]星期.[）)]交易結束後生效", s)
    close_date = to_date(*m.groups()) if m else None     # 「自 X 日交易結束後生效」的 X
    if etf == "0050":
        block = re.search(r"臺灣50指數[（(]?一?[）)]?成分股納入[:：](.*?)成分股候補名單", s)[1]
        add, dele = re.split(r"[（(]?二?[）)]?成分股刪除[:：]", block)
        pat = r"([^\d%]+?)([1-9]\d{3})(?:公眾流通量為([\d.]+)%)?"
        rows = [(side, code, name, float(ff) / 100 if ff else None)
                for side, part in (("add", add), ("del", dele))
                for name, code, ff in re.findall(pat, part)]
        days = None
    else:
        m = re.search(r"成分股納入[（(]\d+[）)][:：](.*?)成分股刪除[（(]\d+[）)][:：](.*?)\*註", s)
        rows = [(side, code, name.rstrip("、"), None)
                for side, part in (("add", m[1]), ("del", m[2]))
                for code, name in re.findall(r"([1-9]\d{3})([^\d]+)", part)]
        n = re.search(r"設有(\d+)個交易日", s)
        days = int(n[1]) if n else None
    return announce, effective, close_date, days, rows


def trading_calendar():
    """實際有加權指數收盤的日子才是交易日：TEJ 指數檔 + 證交所 2026-09 之後。"""
    tej = pd.read_csv(C.RAW / "index_close_tej.zip", dtype=str, encoding="utf-8-sig")
    tej.columns = ["id", "name", "date", "close"]
    days = set(pd.to_datetime(tej.loc[tej.id == "Y9999", "date"], format="%Y%m%d"))
    for f in sorted((C.RAW / "twse").glob("taiex_*.json")):
        for r in json.loads(f.read_text())["data"]:
            days.add(to_date(*r[0].split("/")))
    return pd.DatetimeIndex(sorted(days))


def news_time(event_id):
    """第二來源：只收錄已存下來的新聞頁。回傳 (網址, 發布時間, 內文)。"""
    f = C.RAW / "news" / f"{event_id}.html"
    if not f.exists():
        return None, None, ""
    s = f.read_text(encoding="utf8", errors="ignore")
    t = re.search(r'(?:datePublished"\s*:\s*"|published_time"\s+content="|pubdate"[^>]*content=")(\d{4}-[^"+]+)', s)
    return NEWS_URL[event_id], t[1] if t else None, s


NEWS_URL = {
    "0050_2026Q3": "https://money.udn.com/money/story/5607/9734823",
    "0050_2025Q4": "https://finance.ettoday.net/news/3079256",
    "00919_2025-06": "https://udn.com/news/story/123006/8782409",
    "00919_2026-06": "https://udn.com/news/story/123006/9541228",
    "00919_2026-12": "https://money.udn.com/money/story/5618/9944190",
}
RULE_NEWS = "https://udn.com/news/story/123006/7906196"


def build():
    cal = trading_calendar()
    cal.to_series(name="date").to_csv(C.PROCESSED / "calendar.csv", index=False)
    reviews, out = [], []
    for file_date, title, nid, _ in csv.reader(open(NOTICES / "index.csv", encoding="utf8")):
        files = [f for f in NOTICES.glob(f"{nid}.*") if f.stem == nid]
        if not files:
            continue
        etf = "00919" if "精選高息" in title else "0050"
        A, eff, close_date, days, rows = parse_notice(etf, read_text(files[0]))
        eid = f"0050_{A.year}Q{(A.month + 2) // 3}" if etf == "0050" else f"00919_{A:%Y-%m}"
        i = cal.get_indexer([A])[0]
        assert i >= 0, f"{eid} 公告日 {A.date()} 不是交易日"
        note = []
        if etf == "0050":
            L = cal[cal < eff][-1]                       # 生效日前一個交易日
            if close_date is not None and close_date != L:
                assert close_date in cal
                note.append(f"生效日前一交易日為 {L.date()}（補行交易日），L 依公告採 {close_date.date()}")
                L = close_date
        else:
            if days is None:                             # 公告沒寫天數，依規則修訂日判斷
                new = A >= pd.Timestamp(C.TRANSITION_START)
                days = C.TRANSITION_DAYS_NEW if new else C.TRANSITION_DAYS_OLD
                note.append(f"過渡期天數依新聞：{RULE_NEWS}")
            L = cal[i + days]                            # 過渡期第 1 天為 A+1
        n_add = sum(r[0] == "add" for r in rows)
        reviews.append(dict(event_id=eid, etf=etf, announce_date=A.date(), effective_date=eff.date(),
                            transition_days=days, last_forced_date=L.date(),
                            n_add=n_add, n_del=len(rows) - n_add, notice_id=nid))
        url2, t, body = news_time(eid)
        if t:
            note.append(f"新聞發布時間 {t}")
        for side, code, name, ff in rows:
            short = re.sub(r"[-*＊].*", "", name)
            ok = bool(url2) and (code in body or short in body)
            out.append(dict(event_id=eid, etf=etf, stock_id=code, stock_name=name, side=side,
                            announce_date=A.date(), announce_after_close="", effective_date=eff.date(),
                            transition_days=days, last_forced_date=L.date(), source_url_1=URL.format(nid),
                            source_url_2=url2 if ok else "", status="verified" if ok else "single_source",
                            free_float=ff, note="；".join(note)))
    rv, ev = pd.DataFrame(reviews), pd.DataFrame(out)
    ev["transition_days"] = ev.transition_days.astype("Int64")
    rv["transition_days"] = rv.transition_days.astype("Int64")
    ev.to_csv(C.EVENTS_CSV, index=False, encoding="utf-8-sig")
    rv.to_csv(C.PROCESSED / "reviews.csv", index=False, encoding="utf-8-sig")
    return cal, rv, ev


if __name__ == "__main__":
    cal, rv, ev = build()
    print(rv.to_string())
    g = ev.groupby(["etf", "side"]).agg(events=("event_id", "nunique"), rows=("stock_id", "size"), stocks=("stock_id", "nunique"))
    print(g, ev.status.value_counts().to_dict(), "不重複股票", ev.stock_id.nunique())
