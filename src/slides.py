"""五分鐘簡報用的 seaborn 灰階圖（字級較報告大）。執行：python src/slides.py"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import load
from report import BLACK, FIG, TAB, pct, setup



# ---------- 圖（字級為投影片放大） ----------
def save(fig, name):
    sns.despine(fig)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def forest(ax, d):
    y = np.arange(len(d))
    ax.hlines(y, d.CI低, d.CI高, color="0.4", lw=2)
    sns.scatterplot(x=d.值, y=y, ax=ax, color=BLACK, s=90, zorder=3)
    ax.axvline(0, color="0.2", lw=1, ls=":")
    ax.set_ylim(len(d) - .5, -.6)
    ax.set_ylabel("")
    pct(ax, "x")


def s_placebo():
    p = pd.read_csv(TAB / "T9_placebo.csv").set_index(["組別", "窗口"])
    rows = [("公告前 20 日\n（PRE）", "0050", "PRE"), ("公告後到 L\n（HOLD）", "0050", "HOLD"),
            ("公告後到 L\n只看可交易區間", "0050", "stock_ret"), ("公告後到 L\n只看配對良好者", "0050配對良好", "HOLD")]
    d = pd.DataFrame([dict(值=p.loc[(g, w), "差"], CI低=p.loc[(g, w), "CI低"], CI高=p.loc[(g, w), "CI高"]) for _, g, w in rows])
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    forest(ax, d)
    for i, r in d.iterrows():
        ax.text(r.值, i - .17, f"{r.值 * 100:+.2f}".replace("-", "−"), ha="center", va="bottom", fontsize=14)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=13)
    ax.set_xlabel("新增股減配對股（百分點）與 95% 區間", fontsize=13)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x * 100:.0f}".replace("-", "−"))
    ax.tick_params(axis="x", labelsize=12)
    save(fig, "S3_placebo")


def s_sens():
    s = pd.read_csv(TAB / "T10_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.75), sharey=True)
    for ax, g, t in zip(axes, ("0050", "00919八日"), ("S1：0050", "S2：00919 八日調倉")):
        d = s[s.組別 == g].rename(columns={"淨報酬": "值"}).reset_index(drop=True)
        forest(ax, d)
        ax.set_yticks(range(len(d)), d.面向 + "：" + d.設定, fontsize=12.5)
        ax.set_title(t, fontsize=14)
        ax.set_xlabel("平均淨報酬與 95% 區間", fontsize=13)
        ax.tick_params(axis="x", labelsize=12)
    save(fig, "S4_sens")


def d_volume():
    """發想頁：0050 事件股的異常成交額，證明被動買賣集中在 L。"""
    v = pd.read_csv(TAB / "E4_volume.csv").set_index("day")[["0050_add", "0050_del"]].dropna()
    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    for c, lab, col, ls in (("0050_add", "新增股", BLACK, "-"), ("0050_del", "刪除股", "0.55", "--")):
        sns.lineplot(x=v.index, y=v[c], ax=ax, color=col, linestyle=ls, marker="o", ms=5, lw=1.8, label=lab)
    ax.axhline(1, color="0.4", lw=.8, ls=":")
    ax.set_ylim(0, 3.3)
    ax.axvline(-10, color="0.3", lw=1, ls=":")
    ax.text(-9.7, 2.45, "A 公告日\n（約 L−10）", fontsize=12, va="top")
    ax.set_xlabel("相對最後買賣日 L 的交易日", fontsize=13)
    ax.set_ylabel("成交額 ÷ 平時平均", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(frameon=False, fontsize=13, loc="upper left")
    save(fig, "D1_volume")


def d_trade(data, sid="6446", eid="0050_2024Q3"):
    """執行頁：單筆交易的股價與成交額。"""
    t = pd.read_csv(C.ROOT / "output/trades.csv", dtype={"stock_id": str})
    r = t[(t.event_id == eid) & (t.stock_id == sid)].iloc[0]
    cal, px = data["cal"], data["px"]
    a, i, l = (cal.get_loc(pd.Timestamp(d)) for d in (r.announce_date, r.entry_date, r.exit_date))
    d = pd.DataFrame({k: px[k][sid].iloc[a - 20:l + 11].values for k in ("close", "money")}, index=range(-20, l + 11 - a))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.6, 4.7), sharex=True, gridspec_kw=dict(height_ratios=[2.6, 1]))
    ax.axvspan(i - a, l - a, color="0.92", zorder=0)
    sns.lineplot(x=d.index, y=d.close, ax=ax, color=BLACK, lw=1.8)
    ax.plot([i - a], [r.entry_price], marker="^", ms=10, color=BLACK, mfc="white", mew=1.6)
    ax.plot([l - a], [r.exit_price], marker="v", ms=10, color=BLACK, mfc="white", mew=1.6)
    ax.annotate(f"買進 {r.entry_price:.0f}", (i - a, r.entry_price), xytext=(8, -18), textcoords="offset points", fontsize=13)
    ax.annotate(f"賣出 {r.exit_price:.0f}", (l - a, r.exit_price), xytext=(9, 6), textcoords="offset points", fontsize=13)
    ax.axvline(0, color="0.3", lw=.9, ls=":")
    ax.text(-.4, ax.get_ylim()[1], "公告", fontsize=12, ha="right", va="top")
    ax.set_ylabel("收盤價（元）", fontsize=13)
    bx.bar(d.index, d.money / 1e8, color="0.6", width=.7)
    bx.axvline(0, color="0.3", lw=.9, ls=":")
    bx.set_ylabel("成交額（億）", fontsize=12)
    bx.set_xlabel("相對公告日的交易日", fontsize=13)
    for x in (ax, bx):
        x.tick_params(labelsize=12)
    save(fig, "D2_trade")


def d_pnl():
    """回測頁：S1 每日市值計價的累積淨損益與回撤。"""
    p = pd.read_csv(TAB / "daily_pnl.csv", index_col="date", parse_dates=True)["0050"].dropna()
    c = p.cumsum() / 1e6
    dd = c - c.cummax().clip(lower=0)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.9, 4.7), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    sns.lineplot(x=c.index, y=c.values, ax=ax, color=BLACK, lw=1.4)
    ax.axhline(0, color="0.4", lw=.7)
    ax.set_ylabel("累積淨損益（百萬）", fontsize=12.5)
    bx.fill_between(dd.index, dd, 0, color="0.7", linewidth=0)
    bx.set_ylabel("回撤（百萬）", fontsize=12.5)
    bx.set_xlabel("")
    for x in (ax, bx):
        x.tick_params(labelsize=12)
    save(fig, "D3_pnl")


if __name__ == "__main__":
    setup()
    data = load.load_all()
    d_trade(data)
    for f in (d_volume, d_pnl, s_placebo, s_sens):
        f()
