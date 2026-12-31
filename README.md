# 台股 ETF 換股的價格壓力

檢驗 0050 與 00919 換股造成的價格壓力，扣除成本後能否交易。研究設計見 `output/report.pdf`。

**結論**：0050 有跡象但不可交易（平均淨報酬 +1.68%，95% 區間 −1.53% ～ +4.94%）；00919 沒有證據支持（−0.94%，僅 6 次事件）。

| 檔案 | 內容 |
|---|---|
| `output/report.pdf` | 分析報告（學術論文架構） |
| `output/0109_張鈞傑.pdf` | 五分鐘策略簡報 |
| `docs/results.md` | 結果摘要與六個問答 |
| `docs/decision_log.md` | 所有決定，註明看到結果之前或之後 |
| `docs/data_report.md` | 資料來源、涵蓋期間與缺口 |
| `docs/g2_check.md` | 3 筆交易的人工核對 |
| `data/events.csv`、`data/overlap.csv` | 換股事件、同期其他指數換股 |
| `output/trades.csv` | 每筆交易明細 |

## 重現

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python run_all.py                       # 由 data/raw 重建所有表格與圖，約 30 秒
(cd docs/paper && xelatex main.tex && xelatex main.tex)
.venv/bin/python src/slides.py                    # 簡報用圖
(cd docs/slides && xelatex main.tex && xelatex main.tex)
```

- 需要 `pdftotext`（poppler）與 XeLaTeX；中文字型使用 Windows 的 `mingliu.ttc`、`msjhbd.ttc`。
- 原始資料由 `src/download.py` 下載，可續傳，遇限流即停。
- `data/raw/`、`data/processed/` 含 TEJ 授權資料，不納入版本控制，也不得公開。
- 報告內文的數字為手動撰寫；資料更新後須對照 `output/tables/` 修改。

文件與程式註解中的「SPEC」指事前寫定的研究規格書，未收錄於此。
