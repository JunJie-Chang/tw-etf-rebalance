"""G2 人工核對：以固定 seed 抽 3 筆交易並寫出計算過程（只看這 3 筆，不看整體績效）。"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest, config as C, load

data, ev = load.load_all(), load.load_events()
t = pd.concat([backtest.run_strategy(data, ev, e) for e in ("0050", "00919")], ignore_index=True)
print("成交狀態（不含績效）：", t.groupby("etf").status.value_counts().to_dict(), "順延出場", int((t.delay > 0).sum()))
print(t[(t.status != "ok") | (t.delay > 0)][["event_id", "stock_id", "status", "entry_date", "exit_date", "delay"]].to_string())
name = ev.drop_duplicates("stock_id").set_index("stock_id").stock_name
ix, px, cumf = data["index"], data["px"], data["cumf"]
md = ["# G2：3 筆交易人工核對", "", f"以 seed = {C.SEED} 從 S1、S2 所有成交的新增股交易抽出。", ""]
for k, r in enumerate(t[t.status == "ok"].sample(3, random_state=C.SEED).sort_values("entry_date").itertuples(), 1):
    e, x, s = r.entry_date, r.exit_date, r.stock_id
    adj = cumf.at[e, s] / cumf.at[x, s]
    gross_x = 1 + r.stock_ret
    n = int(((ev.event_id == r.event_id) & (ev.side == "add")).sum())
    md += [f"## {k}. {r.event_id}　{name[s]} {s}", "", "| 項目 | 數值 | 說明 |", "|---|---|---|",
           f"| 公告日 A | {r.announce_date.date()} | |",
           f"| 進場 | {e.date()} 開盤 **{r.entry_price:g}** | 當日漲停價 {r.limit_up:g}，未漲停，可成交 |",
           f"| 出場 | {x.date()} 收盤 **{r.exit_price:g}** | 順延 {r.delay:.0f} 日 |",
           f"| 除權息調整 | ×{adj:.6f} | 持有期間{'無除權息' if abs(adj-1)<1e-12 else '有公司行動'} |",
           f"| 股票報酬 | {r.stock_ret:+.4%} | {r.exit_price:g} ÷ {r.entry_price:g} × {adj:.6f} − 1 |",
           f"| 大盤報酬 | {r.hedge_ret:+.4%} | ({ix.close[e]:,.2f} ÷ {ix.open[e]:,.2f}) × ({ix.tr[x]:,.2f} ÷ {ix.tr[e]:,.2f}) − 1 |",
           f"| 毛報酬 | {r.gross:+.4%} | 股票 − 大盤 |",
           f"| 手續費 | −{r.fee:.4%} | 0.1425% × (1 + {gross_x:.4f}) |",
           f"| 證交稅 | −{r.tax:.4%} | 0.3% × {gross_x:.4f} |",
           f"| 滑價 | −{r.slip:.4%} | 0.10% × (1 + {gross_x:.4f}) |",
           f"| 避險成本 | −{r.hedge_cost:.4%} | 0.02% × 2 |",
           f"| **淨報酬** | **{r.net:+.4%}** | |",
           f"| 部位 | {r.size:,.0f} 元 | min(1 億 ÷ {n} 檔, 1% × ADV20 {r.adv20:,.0f}) |", ""]
(C.ROOT / "docs" / "g2_check.md").write_text("\n".join(md), encoding="utf8")
print("\n".join(md))
