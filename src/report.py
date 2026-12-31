"""報告用圖（seaborn 灰階）與 LaTeX 表格。"""
import re
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from event_study import car_path

FIG, TAB = C.ROOT / "output/figures", C.ROOT / "output/tables"
FONT = Path.home() / ".local/share/fonts/noto-tc/NotoSansTC-Regular.otf"
SRC = "資料來源：臺灣指數公司、證交所、櫃買中心、FinMind、TEJ；作者計算"
BLACK, GRAY, LIGHT = "0.0", "0.5", "0.8"


def setup():
    sns.set_theme(style="ticks", context="paper", font_scale=1.1)
    if FONT.exists():
        fm.fontManager.addfont(str(FONT))
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 100, "savefig.dpi": 300, "axes.linewidth": .8})


def finish(fig, name, note):
    sns.despine(fig)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.text(.01, .012, f"{note}\n{SRC}", fontsize=7, color="0.3", va="bottom")
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def pct(ax, axis="y", d=0):
    getattr(ax, f"{axis}axis").set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=d))


def fig_car(data, ev):
    adds, cal = ev[ev.side == "add"], data["cal"]
    s1, s2 = adds[adds.etf == "0050"], adds[(adds.etf == "00919") & (adds.transition_days == 8)]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for e, lab, ls, c in ((s1, "0050 新增股", "-", BLACK), (s2, "00919 新增股（八日調倉）", "--", GRAY)):
        p = car_path(data, e)
        n = p.notna().sum(axis=1)
        m = p.mean(axis=1).where(n == n.max())              # 只畫所有事件都有資料的天數
        sns.lineplot(x=m.index, y=m.values, ax=ax, color=c, linestyle=ls, lw=1.8, label=f"{lab}，n = {e.event_id.nunique()} 次")
        g = e.drop_duplicates("event_id")
        L = int(np.median([cal.get_loc(b) - cal.get_loc(a) for a, b in zip(g.announce_date, g.last_forced_date)]))
        ax.plot([L], [m[L]], marker="o" if ls == "-" else "s", color=c, ms=7, mfc="white", mew=1.5, zorder=5)
        ax.annotate(f"L（A+{L}）", (L, m[L]), xytext=(6, 9), textcoords="offset points", fontsize=8, color=c)
    ax.axvline(0, color="0.3", lw=.8, ls=":")
    ax.axhline(0, color="0.3", lw=.6)
    ax.text(.4, ax.get_ylim()[0], "A 公告日", fontsize=8, va="bottom")
    ax.set(xlabel="相對公告日的交易日", ylabel="累積異常報酬（CAR）")
    pct(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    finish(fig, "F1_car", "樣本：0050 為 2015-09 至 2026-12，00919 為 2024-05 至 2026-12。L 為各組中位數；未走完的天數不畫。")


def fig_cost():
    w = pd.read_csv(TAB / "T5_cost_waterfall.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.8), sharey=True)
    names = ["毛報酬", "手續費", "證交稅", "滑價", "避險成本", "淨報酬"]
    for ax, g, t in zip(axes, ("0050", "00919八日"), ("S1：0050（35 次、54 筆）", "S2：00919 八日調倉（6 次、71 筆）")):
        v, level = w[g], w[g]["gross"]
        sns.barplot(x=names, y=[v["gross"], 0, 0, 0, 0, v["net"]], ax=ax, color=BLACK, width=.62)
        ax.text(0, v["gross"] + (.0006 if v["gross"] >= 0 else -.0006), f"{v['gross']:+.2%}", ha="center", va="bottom" if v["gross"] >= 0 else "top", fontsize=8)
        for i, k in enumerate(("fee", "tax", "slip", "hedge_cost"), 1):
            ax.bar(i, -v[k], bottom=level, color=LIGHT, edgecolor="0.2", width=.62, lw=.7)
            ax.text(i, level + .0006 if level > 0 else level - v[k] - .0006, f"−{v[k]:.2%}", ha="center", va="bottom" if level > 0 else "top", fontsize=8)
            level -= v[k]
        ax.text(5, v["net"] + (.0006 if v["net"] >= 0 else -.0006), f"{v['net']:+.2%}", ha="center", va="bottom" if v["net"] >= 0 else "top", fontsize=8)
        ax.axhline(0, color="0.2", lw=.8)
        ax.set_title(t, fontsize=9)
        ax.set(xlabel="", ylabel="每次事件平均報酬")
        ax.tick_params(axis="x", labelsize=7.5)
        pct(ax, d=1)
    axes[0].set_ylim(-.0125, .029)
    finish(fig, "F2_cost", "樣本期間同圖 1。滑價單邊 0.10%，手續費不打折。")


def fig_events():
    t = pd.read_csv(TAB / "T4_by_event.csv", dtype={"etf": str})
    t = t[~t.event_id.isin(["00919_2022-12", "00919_2023-05", "00919_2023-12"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 5.6), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, e, n in zip(axes, ("0050", "00919"), ("S1：0050", "S2：00919 八日調倉")):
        d = t[t.etf == e].assign(label=lambda x: x.event_id.str.split("_").str[1])
        d["正負"] = np.where(d.淨報酬 > 0, "獲利", "虧損")
        sns.barplot(data=d, y="label", x="淨報酬", hue="正負", palette={"獲利": BLACK, "虧損": LIGHT}, hue_order=["獲利", "虧損"],
                    dodge=False, ax=ax, edgecolor="0.2", linewidth=.6, width=.72 if e == "0050" else .4)
        ax.axvline(0, color="0.2", lw=.8)
        ax.axvline(d.淨報酬.mean(), color="0.3", lw=1, ls="--")
        ax.set_title(f"{n}（虛線為平均 {d.淨報酬.mean():+.2%}）", fontsize=9)
        ax.set(ylabel="", xlabel="事件淨報酬")
        ax.tick_params(axis="y", labelsize=7)
        pct(ax, "x")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    finish(fig, "F3_events", "每列為一次換股事件，股票等權平均並扣除全部成本。樣本期間同圖 1。")


def fig_placebo():
    p = pd.read_csv(TAB / "T9_placebo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.8), sharey=True)
    for ax, g, t in zip(axes, ("0050", "00919八日"), ("0050（35 次事件）", "00919 八日調倉（6 次事件）")):
        d = p[(p.組別 == g) & p.窗口.isin(["PRE", "HOLD", "POST"])]
        m = d.melt(id_vars="窗口", value_vars=["新增股", "配對股"], var_name="組", value_name="CAR")
        sns.barplot(data=m, x="窗口", y="CAR", hue="組", palette={"新增股": BLACK, "配對股": LIGHT}, edgecolor="0.2", linewidth=.7, ax=ax, width=.7)
        for i, r in enumerate(d.itertuples()):
            ax.text(i, max(r.新增股, r.配對股, 0) + .004, f"差 {r.差:+.1%}\n[{r.CI低:.1%}, {r.CI高:.1%}]", ha="center", fontsize=7)
        ax.axhline(0, color="0.2", lw=.8)
        ax.set_title(t, fontsize=9)
        ax.set(xlabel="", ylabel="平均 CAR")
        pct(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylim(-.06, .1)
    finish(fig, "F4_placebo", "方括號為差異的事件 bootstrap 95% 區間。POST 只含已走完的事件（0050 為 34 次、00919 為 5 次）。")


def fig_sensitivity():
    s = pd.read_csv(TAB / "T10_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.2), sharey=True)
    for ax, g, t in zip(axes, ("0050", "00919八日"), ("S1：0050", "S2：00919 八日調倉")):
        d = s[s.組別 == g].reset_index(drop=True)
        d["設定"] = d.面向 + "：" + d.設定
        ax.hlines(range(len(d)), d.CI低, d.CI高, color="0.4", lw=1.2)
        sns.scatterplot(x=d.淨報酬, y=range(len(d)), ax=ax, color=BLACK, s=32, zorder=3)
        ax.set_yticks(range(len(d)), d.設定, fontsize=7.5)
        ax.axvline(0, color="0.2", lw=.8, ls=":")
        ax.set_title(t, fontsize=9)
        ax.set(xlabel="事件平均淨報酬與 95% 區間", ylabel="")
        pct(ax, "x")
    axes[0].invert_yaxis()
    finish(fig, "F5_sensitivity", "每列只改變一個設定，其餘維持主設定（滑價 0.10%、L 出場、加權報酬指數、全部事件）。")


def fig_pnl():
    t = pd.read_csv(C.ROOT / "output/trades.csv", dtype={"stock_id": str, "etf": str}, parse_dates=["exit_date"])
    t = t[(t.status == "ok") & ((t.etf == "0050") | (t.transition_days == 8))]
    e = t.assign(p=t.net * t["size"]).groupby(["etf", "event_id"]).agg(p=("p", "sum"), d=("exit_date", "max")).reset_index().sort_values("d")
    e["c"] = e.groupby("etf").p.cumsum() / 1e6
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for k, lab, ls, c in (("0050", "S1：0050", "-", BLACK), ("00919", "S2：00919 八日調倉", "--", GRAY)):
        d = e[e.etf == k]
        sns.lineplot(x=d.d, y=d.c, ax=ax, drawstyle="steps-post", color=c, linestyle=ls, lw=1.6, label=lab)
    ax.axhline(0, color="0.2", lw=.6)
    ax.set(xlabel="", ylabel="累積淨損益（百萬元）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    finish(fig, "F6_pnl", "每次事件資金上限 1 億元，單檔不超過 ADV20 的 1%。以事件出場日入帳。")


def figures(data, ev):
    setup()
    fig_car(data, ev)
    for f in (fig_cost, fig_events, fig_placebo, fig_sensitivity, fig_pnl, tables):
        f()


# ---------- LaTeX 表格 ----------
def p2(x):
    return "—" if pd.isna(x) else f"{x * 100:.2f}"


def ci(lo, hi):
    return f"[{p2(lo)}, {p2(hi)}]"


def tex(name, cols, rows, align):
    body = "\n".join(r"\midrule" if r is None else " & ".join(map(str, r)) + r" \\" for r in rows)
    s = f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{' & '.join(cols)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    (C.ROOT / "docs/paper" / f"{name}.tex").write_text(
        re.sub(r"(?<![\w}])-(?=\d)", "$-$", s).replace("%", r"\%"), encoding="utf8")


def tables():
    rd = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)
    G = {"0050": "0050", "00919八日": "00919（八日）", "00919一日": "00919（一日）"}
    c = rd("T1_car")
    rows = []
    for g in G:
        for side, sn in (("add", "新增"), ("del", "刪除")):
            d = c[(c.組別 == g) & (c.方向 == side)].set_index("窗口")
            rows.append([G[g] if side == "add" else "", sn] + [f"{p2(d.平均[w])}" for w in ("PRE", "GAP", "HOLD", "POST")])
            rows.append(["", ""] + [r"{\footnotesize " + ci(d.CI低[w], d.CI高[w]) + "}" for w in ("PRE", "GAP", "HOLD", "POST")])
        rows.append(None)
    tex("t_car", ["組別", "方向", "PRE", "公告跳空", "HOLD", "POST"], rows[:-1], "llcccc")
    t = rd("T3_strategy", index_col=0)
    f = {k: (lambda x: f"{x:.0f}") for k in ("事件數", "交易數")}
    rows = [[k] + [f.get(k, p2)(t.at[k, g]) for g in G] for k in ("事件數", "交易數", "毛報酬", "淨報酬")]
    rows.append(["95% 信賴區間"] + [ci(t.at["CI低", g], t.at["CI高", g]) for g in G])
    rows += [[k] + [p2(t.at[k, g]) for g in G] for k in ("事件中位數", "事件勝率", "事件最差", "單筆平均", "單筆中位數", "單筆勝率", "單筆最差")]
    tex("t_strategy", ["", "S1：0050", "S2：00919（八日）", "00919（一日）"], rows, "lccc")
    q = rd("T9_placebo")
    lab = {"Ret60": "Ret60", "PRE": "PRE", "HOLD": "HOLD", "POST": "POST", "stock_ret": "可交易報酬"}
    rows = []
    for g, n in (("0050", "0050"), ("0050配對良好", "0050（配對良好）"), ("00919八日", "00919（八日）")):
        for i, r in enumerate(q[q.組別 == g].itertuples()):
            rows.append([n if i == 0 else "", lab[r.窗口], r.事件數, p2(r.新增股), p2(r.配對股), p2(r.差), ci(r.CI低, r.CI高)])
        rows.append(None)
    tex("t_placebo", ["組別", "窗口", "事件數", "新增股", "配對股", "差", "95% 區間"], rows[:-1], "llccccc")
    s, rows, last = rd("T10_sensitivity"), [], None
    for (d, k), g in s.groupby(["面向", "設定"], sort=False):
        a, b = (g[g.組別 == x].iloc[0] for x in ("0050", "00919八日"))
        if last and d != last:
            rows.append(None)
        rows.append([d if d != last else "", k, a.事件數, p2(a.淨報酬), ci(a.CI低, a.CI高), b.事件數, p2(b.淨報酬), ci(b.CI低, b.CI高)])
        last = d
    tex("t_sens", ["面向", "設定", "次數", "S1 淨報酬", "95% 區間", "次數", "S2 淨報酬", "95% 區間"], rows, "llcccccc")
    s, rows = rd("T11_capacity"), []
    for g in ("0050", "00919八日"):
        for r in s[s.組別 == g].itertuples():
            rows.append([G[g] if r.資金上限 == 1e7 else "", f"{r.資金上限 / 1e4:,.0f}", f"{r.平均投入 / 1e4:,.0f}", f"{r.投入比例 * 100:.0f}", p2(r.帳戶報酬), f"{r.累積淨損益 / 1e4:,.0f}"])
    tex("t_cap", ["組別", "資金上限", "平均投入", "投入比例（%）", "帳戶報酬（%）", "累積淨損益"], rows, "lccccc")
    s, rows = rd("T12_secondary"), []
    for n, g in s[s.組別 != "00919一日"].groupby("策略", sort=False):
        for i, r in enumerate(g.itertuples()):
            rows.append([n.replace("（理論值，不可執行）", "$^{*}$") if i == 0 else "", G[r.組別], r.事件數, p2(r.毛報酬), p2(r.淨報酬), ci(r.CI低, r.CI高)])
    tex("t_second", ["策略", "組別", "事件數", "毛報酬", "淨報酬", "95% 區間"], rows, "llcccc")
    s = rd("T14_regression")
    rows = [[r.變數.replace("ln(Pressure)", r"$\ln(\mathrm{Pressure})$"), f"{r.係數:.4f}", f"{r.分群標準誤:.4f}", f"{r.t:.2f}", f"{r.p分群:.3f}", f"{r.p_wild:.3f}"] for r in s.itertuples()]
    tex("t_reg", ["變數", "係數", "分群標準誤", "$t$", "$p$（分群）", "$p$（wild bootstrap）"], rows, "lccccc")
