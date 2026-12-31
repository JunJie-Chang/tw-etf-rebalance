"""探索式資料分析（EDA）：樣本組成、資料品質、價量特徵、報酬分配與事件間相依性。"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from load import _json
from event_study import abnormal_returns
from report import BLACK, GRAY, finish, pct, setup, tex
from stats import boot_ci

TAB = C.ROOT / "output" / "tables"
G = {"0050": "0050", "00919_8": "00919（八日）", "00919_1": "00919（一日）"}
SIDE = {"add": "新增", "del": "刪除"}


def features(data, ev):
    """每檔次一列：公告日的規模、流動性、過去漲幅與波動，全部只用公告日（含）以前的資料。"""
    mk = pd.read_parquet(C.PROCESSED / "market.parquet").set_index(["date", "stock_id"])
    cal, px, ret = data["cal"], data["px"], data["ret"]
    ar = abnormal_returns(data)
    info = pd.DataFrame(_json(C.RAW / "finmind/TaiwanStockInfo.json")["data"])
    info = info[info.industry_category != "電子工業"]              # 同一股票有大類與細類兩列時取細類
    ind = info.drop_duplicates("stock_id").set_index("stock_id").industry_category
    rows = []
    for r in ev.itertuples():
        a, l, s = cal.get_loc(r.announce_date), cal.get_loc(r.last_forced_date), r.stock_id
        if s not in ret.columns:
            continue
        w = slice(a - 59, a + 1)
        m = mk.loc[(r.announce_date, s)] if (r.announce_date, s) in mk.index else None
        money = px["money"][s]
        D = r.effective_date - pd.Timedelta(days=28) if r.etf == "0050" else pd.NaT       # 0050 審核資料日：生效日四週前的週一
        k = cal.searchsorted(D, side="right") - 1 if r.etf == "0050" else None
        rows.append(dict(event_id=r.event_id, etf=r.etf, group=r.etf if r.etf == "0050" else f"00919_{int(r.transition_days)}", side=r.side,
                         stock_id=s, name=r.stock_name, announce=r.announce_date, last=r.last_forced_date, hold_days=l - a,
                         industry=ind.get(s), close=px["close"][s].iloc[a],
                         mcap=m.close * m.shares if m is not None else np.nan, board=m.board if m is not None else None,
                         adv20=money.iloc[a - 19:a + 1].mean(),
                         ret60=(1 + ret[s].iloc[w]).prod() - 1, vol60=ret[s].iloc[w].std() * np.sqrt(252),
                         notrade=int((money.iloc[a - 59:l + 1] <= 0).sum()),
                         pre_before_D=ar[s].iloc[a - 19:k + 1].sum() if k else np.nan,
                         pre_after_D=ar[s].iloc[k + 1:a + 1].sum() if k else np.nan, days_D_A=a - k if k else np.nan,
                         hold=ar[s].iloc[a + 1:l + 1].sum()))
    return pd.DataFrame(rows)


def abnormal_volume(data, f, anchor, lo, hi):
    """成交金額 ÷ 事前平均（公告日前第 59 至第 20 日）。以 anchor（announce 或 last）為 0 對齊，先事件內取中位數，再事件間取中位數。"""
    cal, money, out = data["cal"], data["px"]["money"], {}
    for r in f.itertuples():
        a, l = cal.get_loc(r.announce), cal.get_loc(getattr(r, anchor))
        base = money[r.stock_id].iloc[a - 59:a - 19].mean()
        x = pd.Series(money[r.stock_id].iloc[l + lo:l + hi + 1].values)
        x.index = range(lo, lo + len(x))
        out[r.event_id, r.stock_id] = x / base
    d = pd.DataFrame(out).T
    return d.groupby(level=0).median()


def moments(x):
    x = pd.Series(x).dropna()
    return dict(N=len(x), 平均=x.mean(), 標準差=x.std(), 偏態=ss.skew(x), 峰態=ss.kurtosis(x, fisher=False), 最小=x.min(), P5=x.quantile(.05),
                中位數=x.median(), P95=x.quantile(.95), 最大=x.max(), JB_p=ss.jarque_bera(x).pvalue)


def icc(d):
    """同一事件內股票 HOLD 的組內相關（單因子變異數分析，不等組大小）。"""
    g = d.groupby("event_id").hold
    n, k, N = g.size(), g.ngroups, len(d)
    msb = (n * (g.mean() - d.hold.mean()) ** 2).sum() / (k - 1)
    msw = ((d.hold - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), ss.f.sf(msb / msw, k - 1, N - k)


def run(data, ev, save):
    f = features(data, ev)
    f.to_csv(TAB / "eda_features.csv", index=False, encoding="utf-8-sig")
    rows = []
    for (g, s), d in f.groupby(["group", "side"]):
        for c, k in (("mcap", 1e8), ("adv20", 1e8), ("close", 1), ("ret60", 1), ("vol60", 1)):
            x = d[c].dropna() / k
            rows.append(dict(組別=g, 方向=s, 變數=c, N=len(x), P25=x.quantile(.25), 中位數=x.median(), P75=x.quantile(.75), 最小=x.min(), 最大=x.max()))
    save(pd.DataFrame(rows), "E1_features")
    ar, cal, m = abnormal_returns(data), data["cal"], {}
    for g, d in f[f.side == "add"].groupby("group"):
        day = [ar[r.stock_id].iloc[cal.get_loc(r.announce) - 19:cal.get_loc(r.last) + 21] for r in d.itertuples()]
        m[f"{g} 日AR"] = moments(pd.concat(day))
        m[f"{g} HOLD個股"] = moments(d.hold)
        m[f"{g} HOLD事件"] = moments(d.groupby("event_id").hold.mean())
    save(pd.DataFrame(m).T, "E2_moments")
    save(pd.DataFrame({g: dict(zip(("ICC", "p"), icc(f[(f.side == "add") & (f.group == g)]))) for g in G}).T, "E3_icc")
    vol = {(g, s): abnormal_volume(data, d, *(("last", -20, 10) if g == "0050" else ("announce", -10, 15))).median()
           for (g, s), d in f.groupby(["group", "side"])}
    vol = pd.DataFrame(vol)
    flat = vol.set_axis([f"{g}_{x}" for g, x in vol.columns], axis=1).rename_axis("day").reset_index()
    save(flat, "E4_volume")
    a = f[(f.etf == "0050") & (f.side == "add")].groupby("event_id")
    parts = {n: a[c].mean() for n, c in (("A−19 至審核資料日", "pre_before_D"), ("審核資料日後至 A", "pre_after_D"))}
    save(pd.DataFrame({k: dict(平均=x.mean(), CI低=boot_ci(x)[0], CI高=boot_ci(x)[1]) for k, x in parts.items()}).T, "E5_pre_split")
    sec = f.industry.map(sector)
    save(f.groupby([f.group, f.side, sec]).size().unstack(fill_value=0), "E6_sector")
    figures(f, vol, data)
    tables(f, pd.DataFrame(m).T)
    return f


def sector(x):
    if x in ("半導體業", "金融保險", "金融保險業", "航運業"):
        return x.replace("金融保險業", "金融保險")
    return "其他電子" if any(k in str(x) for k in ("電子", "電腦", "光電", "通信", "資訊")) else "其他產業"


# ---------- 圖 ----------
def figures(f, vol, data):
    setup()
    d = f[f.group != "00919_1"].assign(組別=lambda x: x.group.map({"0050": "0050", "00919_8": "00919 八日"}), 方向=lambda x: x.side.map(SIDE),
                                       市值=np.log10(f.mcap / 1e8), 成交=np.log10(f.adv20 / 1e8))
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.4))
    for ax, c, t in zip(axes, ("市值", "成交", "ret60", "vol60"), ("總市值（億元）", "20 日均成交額（億元）", "前 60 日報酬", "年化波動度")):
        sns.boxplot(data=d, x="組別", y=c, hue="方向", palette={"新增": "0.35", "刪除": "0.85"}, ax=ax, width=.7, linewidth=.8, fliersize=2, linecolor="0.1")
        ax.set_title(t, fontsize=9)
        ax.set(xlabel="", ylabel="")
        ax.tick_params(labelsize=7.5)
        if c in ("市值", "成交"):
            k = range(2, 5) if c == "市值" else range(-1, 3)
            ax.set_yticks(list(k), [f"{10.0 ** i:,.0f}" if i >= 0 else "0.1" for i in k])
        else:
            pct(ax)
        ax.legend(frameon=False, fontsize=7, loc="best") if c == "ret60" else ax.get_legend().remove()
    finish(fig, "E1_features", "0050 新增、刪除各 54 檔次；00919 八日調倉新增 71、刪除 61 檔次。市值與成交額為對數刻度。皆以公告日以前資料計算。")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, g, t in zip(axes, ("0050", "00919_8"), ("0050（35 次，以 L 對齊）", "00919 八日調倉（6 次，以 A 對齊）")):
        for s, c, ls in (("add", BLACK, "-"), ("del", GRAY, "--")):
            v = vol[(g, s)].dropna()
            sns.lineplot(x=v.index, y=v.values, ax=ax, color=c, linestyle=ls, marker="o", ms=4, lw=1.4, label=SIDE[s])
        ax.axhline(1, color="0.3", lw=.7, ls=":")
        if g == "0050":
            ax.axvline(-10, color="0.3", lw=.9, ls=":")          # A 到 L 的中位數為 10 個交易日
            ax.text(-9.7, 3.3, "A 公告日\n（約 L−10）", fontsize=7.5, va="top")
        if g == "00919_8":
            ax.axvspan(-.4, 7.4, color="0.9", zorder=0)
            ax.axvline(8, color="0.3", lw=.9, ls=":")
            ax.text(8.2, 4.05, "本文的 L", fontsize=7.5)
            ax.text(3.5, 4.05, "A 至 A+7", fontsize=7.5, ha="center")
        ax.set_title(t, fontsize=9)
        ax.set(xlabel="相對 L 的交易日" if g == "0050" else "相對 A 的交易日", ylabel="異常成交額（倍）")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylim(0, 4.4)
    finish(fig, "E2_volume", "成交金額除以公告日前第 59 至第 20 日的平均；先取事件內中位數，再取事件間中位數。")

    ar, cal = abnormal_returns(data), data["cal"]
    x = pd.concat([ar[r.stock_id].iloc[cal.get_loc(r.announce) - 19:cal.get_loc(r.last) + 21] for r in f[(f.side == "add") & (f.group == "0050")].itertuples()]).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    sns.histplot(x=x, bins=60, stat="density", ax=axes[0], color="0.75", edgecolor="0.4", linewidth=.3)
    g = np.linspace(x.min(), x.max(), 300)
    axes[0].plot(g, ss.norm.pdf(g, x.mean(), x.std()), color=BLACK, lw=1.3)
    axes[0].set_title("0050 新增股日異常報酬（黑線為常態分配）", fontsize=8.5)
    axes[0].set(xlabel="日異常報酬", ylabel="密度")
    pct(axes[0], "x")
    (q, y), (b, a, _) = ss.probplot(x, dist="norm")
    axes[1].scatter(q, y, s=5, color="0.3")
    axes[1].plot(q, a + b * q, color=BLACK, lw=1)
    axes[1].set_title("常態機率圖", fontsize=8.5)
    axes[1].set(xlabel="理論分位數", ylabel="樣本分位數")
    pct(axes[1])
    finish(fig, "E3_returns", f"窗口為 A−19 至 L+20，共 {len(x):,} 個股票日。")

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.0), gridspec_kw=dict(height_ratios=[1, 1]))
    for ax, g, t in zip(axes, ("0050", "00919_8"), ("0050：事件內相關不顯著", "00919 八日調倉：同一事件的股票同漲同跌")):
        d = f[(f.group == g) & (f.side == "add")].assign(e=lambda x: x.event_id.str.split("_").str[1])
        sns.stripplot(data=d, x="e", y="hold", ax=ax, color="0.45", size=3.5, jitter=.12)
        m = d.groupby("e", sort=False).hold.mean()
        ax.scatter(range(len(m)), m, marker="_", s=90 if g == "0050" else 400, color=BLACK, lw=1.8, zorder=4)
        ax.axhline(0, color="0.3", lw=.7)
        ax.set_title(t, fontsize=9)
        ax.set(xlabel="", ylabel="個股 HOLD CAR")
        ax.tick_params(axis="x", labelsize=6.5 if g == "0050" else 8, rotation=90 if g == "0050" else 0)
        pct(ax)
    finish(fig, "E4_events", "每點為一檔新增股，橫線為事件平均。HOLD 為 A+1 至 L。")


# ---------- LaTeX 表格 ----------
def tables(f, mom):
    rows = []
    for c, n, k, d in (("mcap", "總市值（億元）", 1e8, 0), ("adv20", "20 日均成交額（億元）", 1e8, 1), ("close", "收盤價（元）", 1, 1), ("ret60", "前 60 日報酬（%）", .01, 1), ("vol60", "年化波動度（%）", .01, 1)):
        for i, s in enumerate(("add", "del")):
            q = [f[(f.group == g) & (f.side == s)][c].quantile([.25, .5, .75]) / k for g in ("0050", "00919_8", "00919_1")]
            rows.append([n if i == 0 else "", SIDE[s]] + [f"{x[.5]:,.{d}f} [{x[.25]:,.{d}f}, {x[.75]:,.{d}f}]" for x in q])
    tex("t_eda", ["特徵", "方向", "0050", "00919（八日）", "00919（一日）"], rows, "llccc")
    rows = []
    for g in ("0050", "00919_8"):
        for i, (k, n) in enumerate((("日AR", "日異常報酬"), ("HOLD個股", "HOLD（個股）"), ("HOLD事件", "HOLD（事件平均）"))):
            r = mom.loc[f"{g} {k}"]
            rows.append([G[g] if i == 0 else "", n, f"{r.N:,.0f}"] + [f"{r[c] * 100:.2f}" for c in ("平均", "標準差", "最小", "中位數", "最大")] + [f"{r.偏態:.2f}", f"{r.峰態:.2f}"])
    tex("t_moments", ["組別", "變數", "N", "平均", "標準差", "最小", "中位數", "最大", "偏態", "峰態"], rows, "llcccccccc")
    names = lambda d: "、".join(f"{r.stock_id} {r.name_}" for r in d.rename(columns={"name": "name_"}).itertuples())
    for etf, out in (("0050", "t_ev0050"), ("00919", "t_ev00919")):
        rows = []
        for e, d in f[f.etf == etf].sort_values("announce").groupby("event_id", sort=False):
            a, b = d[d.side == "add"], d[d.side == "del"]
            tag = e.split("_")[1] + ("$^{\\dagger}$" if etf == "00919" and d.group.iloc[0] == "00919_1" else "")
            rows.append([tag, f"{d.announce.iloc[0]:%Y/%m/%d}", f"{d['last'].iloc[0]:%m/%d}", names(a), names(b)] + [f"{x.ret60.mean() * 100:+.0f}".replace("-", "$-$") for x in (a, b)])
        body = "\n".join(" & ".join(r).replace("%", "\\%") + r" \\[2pt]" for r in rows)
        (C.ROOT / "docs/paper" / f"{out}.tex").write_text(body + "\n", encoding="utf8")


if __name__ == "__main__":
    import load
    data, ev = load.load_all(), load.load_events()
    f = run(data, ev, lambda d, n: (d.to_csv(TAB / f"{n}.csv", encoding="utf-8-sig"), print(f"\n## {n}\n{d.round(3).to_string()}")))
