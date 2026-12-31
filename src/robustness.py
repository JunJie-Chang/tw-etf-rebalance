"""G4：安慰劑、敏感度、重疊、容量、次要策略、壓力與迴歸。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest as B
import config as C
import placebo as P
from load import _json, _num
from stats import boot_ci, summarize


# ---------- 安慰劑 ----------
def panel(data):
    """還原開盤／收盤：FinMind 有的用自算，其餘用 TEJ。"""
    tej, out = P.tej_panel(), {}
    for k in ("open", "close"):
        own = data["px"][k] / data["cumf"]
        rest = tej[k].reindex(own.index)
        out[k] = pd.concat([own, rest[[c for c in rest.columns if c not in own.columns]]], axis=1)
    return out


def stock_windows(data, pn, sid, a, l):
    """單檔股票的 Ret60、PRE、HOLD、POST 與可交易毛報酬。a、l 為 A、L 的位置。"""
    cal, ix = data["cal"], data["index"]
    c = pn["close"][sid]
    r = c / c.ffill().shift() - 1
    ar = (r - ix.tr.pct_change()).fillna(0)
    base, end = c.iloc[:a - 60].dropna(), c.iloc[:a].dropna()
    ret60 = end.iloc[-1] / base.iloc[-1] - 1 if len(base) and len(end) else np.nan
    p0, ex = pn["open"][sid].iloc[a + 1], c.iloc[l:l + 11].dropna()
    trade = ex.iloc[0] / p0 - 1 if p0 > 0 and len(ex) else np.nan
    post = ar.iloc[l + 1:l + 21].sum() if l + 20 < len(cal) else np.nan
    return dict(Ret60=ret60, PRE=ar.iloc[a - 19:a + 1].sum(), HOLD=ar.iloc[a + 1:l + 1].sum(), POST=post, stock_ret=trade)


def placebo_pairs(data, ev):
    """步驟二：30 檔候選中取 Ret60 最接近的 3 檔，並套用相同窗口。"""
    cand, pn, cal = pd.read_csv(P.CAND, dtype=str), panel(data), data["cal"]
    e, rows, memo = ev.drop_duplicates("event_id").set_index("event_id"), [], {}

    def win(eid, sid):
        if (eid, sid) not in memo:
            memo[eid, sid] = stock_windows(data, pn, sid, cal.get_loc(e.announce_date[eid]), cal.get_loc(e.last_forced_date[eid]))
        return memo[eid, sid]

    for (eid, sid), g in cand.groupby(["event_id", "stock_id"], sort=False):
        t = win(eid, sid)
        w = {c: win(eid, c) for c in g.control if c in pn["close"].columns}
        ok = {c: v for c, v in w.items() if np.isfinite(v["Ret60"]) and np.isfinite(v["stock_ret"])}
        if not np.isfinite(t["Ret60"]) or len(ok) < 3:
            rows.append(dict(event_id=eid, stock_id=sid, matched=False))
            continue
        pick = sorted(ok, key=lambda c: abs(ok[c]["Ret60"] - t["Ret60"]))[:3]
        m = pd.DataFrame([ok[c] for c in pick]).mean()
        rows.append(dict(event_id=eid, stock_id=sid, matched=True, controls=" ".join(pick),
                         **{f"T_{k}": v for k, v in t.items()}, **{f"C_{k}": m[k] for k in t}))
    d = pd.DataFrame(rows)
    d["etf"], d["transition_days"] = d.event_id.map(e.etf), d.event_id.map(e.transition_days)
    d["announce_date"] = d.event_id.map(e.announce_date)
    return d


def placebo_table(pairs, groups):
    rows, m = [], pairs[pairs.matched]
    sets = groups(m)
    good = m[(m.T_Ret60 - m.C_Ret60).abs() < 0.10]           # 事後探索：配對良好子集
    sets["0050配對良好"] = good[good.etf == "0050"]
    for g, d in sets.items():
        for w in ("Ret60", "PRE", "HOLD", "POST", "stock_ret"):
            x = d.dropna(subset=[f"T_{w}", f"C_{w}"]).groupby("event_id")[[f"T_{w}", f"C_{w}"]].mean()
            diff = x.iloc[:, 0] - x.iloc[:, 1]
            lo, hi = boot_ci(diff)
            rows.append(dict(組別=g, 窗口=w, 事件數=len(x), 新增股=x.iloc[:, 0].mean(), 配對股=x.iloc[:, 1].mean(), 差=diff.mean(), CI低=lo, CI高=hi))
    return pd.DataFrame(rows)


# ---------- 重疊與敏感度 ----------
def overlap_flags(ev, cal):
    ov = pd.read_csv(C.ROOT / "data/overlap.csv", dtype={"stock_id": str}, parse_dates=["announce_date"])
    allc = pd.concat([ov.assign(src=ov.index_name)[["announce_date", "stock_id", "src"]], ev.assign(src=ev.etf)[["announce_date", "stock_id", "src"]]])
    out = {}
    for r in ev[ev.side == "add"].itertuples():
        a = cal.get_loc(r.announce_date)
        x = allc[(allc.stock_id == r.stock_id) & (allc.src != r.etf) & (allc.announce_date >= cal[a - 10]) & (allc.announce_date <= r.last_forced_date)]
        out[r.event_id, r.stock_id] = len(x) > 0
    return out


def most_influential(t):
    x = t[t.status == "ok"].groupby("event_id").net.mean()
    loo = {k: abs(x.drop(k).mean() - x.mean()) for k in x.index}
    return max(loo, key=loo.get)


def rebenchmark(t, pairs):
    """以配對股票取代大盤：毛報酬 = 股票 − 3 檔配對股的平均（同樣開盤進、收盤出）。"""
    m = pairs[pairs.matched].set_index(["event_id", "stock_id"]).C_stock_ret
    t = t.copy()
    c = [m.get(k, np.nan) for k in zip(t.event_id, t.stock_id)]
    t["net"] = t.net + t.hedge_ret - c
    t["gross"] = t.gross + t.hedge_ret - c
    return t.dropna(subset=["net"])


def sensitivity(data, ev, pairs, groups):
    run = lambda **k: pd.concat([B.run_strategy(data, ev, e, **k) for e in ("0050", "00919")], ignore_index=True)
    base, rows = run(), []

    def add(dim, label, t):
        for g, v in groups(t).items():
            if g != "00919一日" and len(v):
                s = summarize(v)
                rows.append({"面向": dim, "設定": label, "組別": g, **{k: s[k] for k in ("事件數", "交易數", "毛報酬", "淨報酬", "CI低", "CI高", "事件勝率")}})
    for s in C.SLIPPAGE_GRID:
        add("滑價", f"{s:.2%}", run(slip=s))
    for k, lab in ((-1, "L−1"), (0, "L"), (1, "L+1")):
        add("出場日", lab, run_exit(data, ev, k))
    add("基準", "加權報酬指數", base)
    add("基準", "配對股票", rebenchmark(base, pairs))
    add("樣本", "全部", base)
    f = overlap_flags(ev, data["cal"])
    base["overlap"] = [f[k] for k in zip(base.event_id, base.stock_id)]
    add("樣本", "排除重疊", base[~base.overlap])
    drop = [most_influential(v) for g, v in groups(base).items() if g != "00919一日"]
    add("樣本", "排除影響最大事件", base[~base.event_id.isin(drop)])
    return pd.DataFrame(rows), base, drop


def run_exit(data, ev, shift):
    """一日調倉事件沒有 L−1 可出場，排除（本來就不在主結果）。"""
    e = ev[~((ev.etf == "00919") & (ev.transition_days == 1))]
    return pd.concat([B.run_strategy(data, e, x, exit_shift=shift) for x in ("0050", "00919")], ignore_index=True)


def capacity(data, ev, groups):
    rows = []
    for cap in C.CAPACITY_CAPITALS:
        t = pd.concat([B.run_strategy(data, ev, e, capital=cap) for e in ("0050", "00919")])
        for g, v in groups(t).items():
            v = v[v.status == "ok"]
            inv, pnl = v.groupby("event_id")["size"].sum(), (v.net * v["size"]).groupby(v.event_id).sum()
            rows.append(dict(組別=g, 資金上限=cap, 平均投入=inv.mean(), 投入比例=inv.mean() / cap, 帳戶報酬=pnl.mean() / cap, 每事件淨損益=pnl.mean(), 累積淨損益=pnl.sum()))
    return pd.DataFrame(rows)


# ---------- 次要策略 ----------
def secondary(data, ev, groups):
    out = []
    t = pd.concat([B.run_strategy(data, ev, e, side="del") for e in ("0050", "00919")])
    cost = t[["fee", "tax", "slip", "hedge_cost"]].sum(axis=1)
    t["gross"] = -t.gross
    t["net"] = t.gross - cost
    out.append(("放空刪除股（理論值，不可執行）", t))
    r3, cal = [], data["cal"]
    for (etf, eid), g in ev[ev.side == "del"].groupby(["etf", "event_id"], sort=False):
        l = cal.get_loc(g.last_forced_date.iloc[0])
        for r in B.simulate(data, list(g.stock_id), l + 1, l + C.S3_HOLD_DAYS, cal[l]):
            r3.append(dict(event_id=eid, etf=etf, announce_date=g.announce_date.iloc[0], transition_days=g.transition_days.iloc[0], **r))
    out.append(("S3 刪除股反轉", pd.DataFrame(r3)))
    return pd.DataFrame([{"策略": n, "組別": g, **summarize(v)} for n, t in out for g, v in groups(t).items()])


# ---------- 壓力與迴歸 ----------
def pressure(data, ev):
    mk = pd.read_parquet(C.PROCESSED / "market.parquet")
    close, rows = data["px"]["close"].ffill(), []       # 無成交日用最近收盤價
    for eid, g in ev[ev.side == "add"].groupby("event_id", sort=False):
        A, etf = g.announce_date.iloc[0], g.etf.iloc[0]
        units = {r[0]: _num(r[3]) for r in _json(C.RAW / f"twse/shares/{A:%Y%m%d}.json")["data"]}
        aum = sum(units[f] * close.at[A, f] for f in (("0050", "006208") if etf == "0050" else ("00919",)))
        s = mk[(mk.date == A)].set_index("stock_id")
        cap = s.close * s.shares
        top50 = cap[s.board == "TSE"].nlargest(50).sum()
        n = 30 if A < pd.Timestamp("2025-04-25") else 40
        for r in g.itertuples():
            w = cap[r.stock_id] * r.free_float / top50 if etf == "0050" else 1 / n
            adv = data["px"]["money"][r.stock_id].loc[:A].iloc[-C.ADV_DAYS:].mean()
            rows.append(dict(event_id=eid, stock_id=r.stock_id, aum=aum, weight=w, adv20=adv, pressure=aum * w / adv))
    return pd.DataFrame(rows)


def cluster_ols(y, X, cl):
    """OLS 與分群標準誤（CR1）。"""
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    ids = np.unique(cl)
    S = sum(np.outer(v, v) for v in (X[cl == c].T @ u[cl == c] for c in ids))
    G, (n, k) = len(ids), X.shape
    V = XtX @ S @ XtX * G / (G - 1) * (n - 1) / (n - k)
    return b, np.sqrt(np.diag(V)), u


def regression(car, pairs, pr, reps=9999):
    """CAR_HOLD = α + β ln(Pressure) + γ Ret60 + δ Short + ε；wild cluster bootstrap p 值（限制虛無假設）。"""
    from scipy import stats as st
    d = car[(car.side == "add") & ((car.etf == "0050") | (car.transition_days == 8))]
    d = d.merge(pr[["event_id", "stock_id", "pressure"]]).merge(pairs[["event_id", "stock_id", "T_Ret60"]]).dropna(subset=["HOLD", "pressure", "T_Ret60"])
    names = ["常數", "ln(Pressure)", "Ret60", "Short"]
    X = np.column_stack([np.ones(len(d)), np.log(d.pressure), d.T_Ret60, (d.etf == "00919").astype(float)])
    y, cl = d.HOLD.to_numpy(), pd.factorize(d.announce_date)[0]
    b, se, _ = cluster_ols(y, X, cl)
    G, rng, rows = cl.max() + 1, np.random.default_rng(C.SEED), []
    for j, nm in enumerate(names):
        Xr = np.delete(X, j, axis=1)
        fit = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
        u, t0, hit = y - fit, b[j] / se[j], 0
        for _ in range(reps):
            bs, ss, _ = cluster_ols(fit + u * rng.choice([-1.0, 1.0], G)[cl], X, cl)
            hit += abs(bs[j] / ss[j]) >= abs(t0)
        rows.append(dict(變數=nm, 係數=b[j], 分群標準誤=se[j], t=t0, p分群=2 * st.t.sf(abs(t0), G - 1), p_wild=(hit + 1) / (reps + 1)))
    out = pd.DataFrame(rows)
    out["N"], out["群數"] = len(d), G
    out["R2"] = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return out, d


def pressure_split(t, pr, groups):
    rows = []
    for g, v in groups(t.merge(pr[["event_id", "stock_id", "pressure"]])).items():
        if g == "00919一日":
            continue
        hi = v.pressure >= v.pressure.median()
        for lab, x in (("高壓力", v[hi]), ("低壓力", v[~hi])):
            s = summarize(x)
            rows.append({"組別": g, "分組": lab, "壓力中位數": x.pressure.median(), **{k: s[k] for k in ("事件數", "交易數", "淨報酬", "CI低", "CI高")}})
    return pd.DataFrame(rows)


def h3_test(t, groups):
    """H3：00919（八日）− 0050 的事件平均毛報酬差，兩組各自重抽。"""
    g = groups(t[t.status == "ok"])
    a, b = (g[k].groupby("event_id").gross.mean().to_numpy() for k in ("00919八日", "0050"))
    rng = np.random.default_rng(C.SEED)
    d = rng.choice(a, (C.BOOT_N, len(a))).mean(1) - rng.choice(b, (C.BOOT_N, len(b))).mean(1)
    return pd.DataFrame([dict(差=a.mean() - b.mean(), CI低=np.percentile(d, 2.5), CI高=np.percentile(d, 97.5))])
