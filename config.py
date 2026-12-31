"""所有參數只放這裡（SPEC 第 6 節的參數已預先固定，不得事後調整）。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
EVENTS_CSV = ROOT / "data" / "events.csv"

# --- 事件 ---
# 00919 自 2024-05-13 起由一日調倉改為八日調倉（來源見 docs/data_report.md）
TRANSITION_START = "2024-05-13"
TRANSITION_DAYS_NEW = 8
TRANSITION_DAYS_OLD = 1

# --- 事件窗口（交易日）---
PRE_DAYS = 19        # PRE  = [A-19, A]
POST_DAYS = 20       # POST = [L+1, L+20]
ADV_DAYS = 20

# --- 部位 ---
CAPITAL = 1e8
CAPACITY_CAPITALS = [1e7, 1e8, 1e9]
MAX_ADV_SHARE = 0.01
S3_HOLD_DAYS = 10

# --- 成本 ---
FEE = 0.001425       # 買賣各一次
TAX = 0.003          # 賣出
SLIPPAGE = 0.0010    # 單邊
SLIPPAGE_GRID = [0.0, 0.0010, 0.0025]
HEDGE_COST = 0.0002  # 單邊合計

# --- 統計 ---
BOOT_N = 10_000
SEED = 20260109
