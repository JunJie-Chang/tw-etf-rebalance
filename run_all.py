"""從 data/raw 重現全部表格。執行：python run_all.py"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import backtest as B, config as C, events, event_study as E, load, market, overlap, placebo, robustness as R, report, eda, performance
from stats import boot_ci, summarize

TAB = C.ROOT / "output" / "tables"


def save(df, name):
    df.to_csv(TAB / f"{name}.csv", encoding="utf-8-sig", index=not isinstance(df.index, pd.RangeIndex))
    print(f"\n### {name}\n{df.round(4).to_string()}")


def groups(t):
    """報告分組：0050、00919 八日（主）、00919 一日（單獨列出）。"""
    return {"0050": t[t.etf == "0050"], "00919八日": t[(t.etf == "00919") & (t.transition_days == 8)],
            "00919一日": t[(t.etf == "00919") & (t.transition_days == 1)]}


def main_results(data, ev):
    # --- CAR ---
    car = E.car_table(data, ev)
    car.to_csv(TAB / "car_by_stock.csv", index=False, encoding="utf-8-sig")
    rows = []
    for g, d in groups(car).items():
        for side, s in d.groupby("side"):
            for w in ("PRE", "GAP", "HOLD", "POST"):
                x = s.dropna(subset=[w]).groupby("event_id")[w].mean()
                rows.append(dict(組別=g, 方向=side, 窗口=w, 事件數=len(x), 平均=x.mean(), CI低=boot_ci(x)[0], CI高=boot_ci(x)[1], 正比例=(x > 0).mean()))
    save(pd.DataFrame(rows), "T1_car")
    a = car[(car.etf == "0050") & (car.side == "add")]
    period = a.announce_date.dt.year.map(lambda y: "2015-2020" if y <= 2020 else "2021-2026")
    x = a.groupby([period, "event_id"]).HOLD.mean()
    save(pd.DataFrame({p: dict(事件數=len(v), HOLD=v.mean(), CI低=boot_ci(v)[0], CI高=boot_ci(v)[1]) for p, v in x.groupby(level=0)}).T, "T2_0050_decay_car")

    # --- 回測 ---
    t = pd.concat([B.run_strategy(data, ev, e) for e in ("0050", "00919")], ignore_index=True)
    t.to_csv(C.ROOT / "output" / "trades.csv", index=False, encoding="utf-8-sig")
    G = groups(t)
    save(pd.DataFrame({k: summarize(v) for k, v in G.items()}), "T3_strategy")
    ok = t[t.status == "ok"]
    save(ok.groupby(["etf", "event_id"], sort=False).agg(檔數=("net", "size"), 股票=("stock_ret", "mean"), 大盤=("hedge_ret", "mean"),
         毛報酬=("gross", "mean"), 淨報酬=("net", "mean"), 投入金額=("size", "sum")).assign(
         帳戶報酬=ok.assign(p=ok.net * ok["size"]).groupby(["etf", "event_id"], sort=False).p.sum() / C.CAPITAL), "T4_by_event")
    save(pd.DataFrame({k: v[v.status == "ok"].groupby("event_id")[["gross", "fee", "tax", "slip", "hedge_cost", "net"]].mean().mean() for k, v in G.items()}), "T5_cost_waterfall")
    s1 = G["0050"].assign(p=G["0050"].announce_date.dt.year.map(lambda y: "2015-2020" if y <= 2020 else "2021-2026"))
    save(pd.DataFrame({k: summarize(v) for k, v in s1.groupby("p")}), "T6_S1_subperiod")
    pnl = {}
    for k, v in G.items():
        o = v[v.status == "ok"]
        c = (o.net * o["size"]).groupby(o.event_id, sort=False).sum().cumsum()
        pnl[k] = dict(累積淨損益元=c.iloc[-1], 最大回撤元=(c.clip(lower=0).cummax() - c).max(), 平均投入元=o.groupby("event_id")["size"].sum().mean())
    save(pd.DataFrame(pnl), "T7_pnl")
    performance.run(data, t, groups, save)          # 每日市值計價：Sharpe、最大回撤、週轉率

    # --- 滑價（判定標準需要 0.25%）---
    slip = {}
    for s in C.SLIPPAGE_GRID:
        for k, v in groups(pd.concat([B.run_strategy(data, ev, e, slip=s) for e in ("0050", "00919")])).items():
            slip.setdefault(k, {})[f"{s:.2%}"] = summarize(v)["淨報酬"]
    save(pd.DataFrame(slip), "T8_slippage")
    return t, car


def robustness_results(data, ev, t, car):
    pairs = R.placebo_pairs(data, ev)
    pairs.to_csv(TAB / "placebo_pairs.csv", index=False, encoding="utf-8-sig")
    print("安慰劑未配對：", int((~pairs.matched).sum()), "/", len(pairs))
    save(R.placebo_table(pairs, groups), "T9_placebo")
    sens, base, drop = R.sensitivity(data, ev, pairs, groups)
    print("重疊比例", base.groupby("etf").overlap.mean().round(3).to_dict(), "影響最大事件", drop)
    save(sens, "T10_sensitivity")
    save(R.capacity(data, ev, groups), "T11_capacity")
    save(R.secondary(data, ev, groups), "T12_secondary")
    pr = R.pressure(data, ev)
    pr.to_csv(TAB / "pressure.csv", index=False, encoding="utf-8-sig")
    save(R.pressure_split(t, pr, groups), "T13_pressure_split")
    save(R.regression(car, pairs, pr)[0], "T14_regression")
    save(R.h3_test(t, groups), "T15_h3")


if __name__ == "__main__":
    events.build()
    overlap.build()
    market.build()
    data, ev = load.load_all(), load.load_events()
    placebo.candidates(ev, load.load_calendar())
    robustness_results(data, ev, *main_results(data, ev))
    report.figures(data, ev)
    eda.run(data, ev, save)
