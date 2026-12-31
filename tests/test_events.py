import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import events


@pytest.fixture(scope="module")
def built():
    return events.build()


def test_calendar_L(built):
    """SPEC 測試 1：2025-12-16 公告、8 日過渡期，L = 2025-12-29。"""
    _, rv, _ = built
    r = rv.set_index("event_id").loc["00919_2025-12"]
    assert (str(r.announce_date), r.transition_days, str(r.last_forced_date)) == ("2025-12-16", 8, "2025-12-29")


def test_seeds(built):
    """SPEC 4.4 種子名單（0050 有給代號者與 00919）必須與官方公告一致。"""
    _, _, ev = built
    seeds = {
        "0050_2024Q1": ("3661", "9910"), "0050_2025Q3": ("6919 2059", "6446 1101"),
        "0050_2025Q4": ("3665 2360 3653 2408", "5871 4938 5876 2609"),
        "0050_2026Q2": ("3665 3443 8046 4958", "6919 2002 1301 2207"), "0050_2026Q3": ("6446", "3661"),
        "00919_2024-12": ("1442 2348 2393 2606 2637 3592 5522 8299", "2211 2548 3014 3264 5483 5536 8016 8070"),
        "00919_2025-12": ("1215 2027 2211 2357 2887 3036 3702 8422", "1442 2371 2393 2439 2520 3592 5508 8299"),
        "00919_2026-12": ("3702 3036 3260 2376 2451 2548 2851 8926", "2211 2379 2618 2891 3293 4763 4915 6890"),
    }
    for eid, (add, dele) in seeds.items():
        e = ev[ev.event_id == eid]
        assert set(e[e.side == "add"].stock_id) == set(add.split()), eid
        assert set(e[e.side == "del"].stock_id) == set(dele.split()), eid


def test_order_and_balance(built):
    _, rv, ev = built
    t = rv[rv.etf == "0050"]
    assert (t.n_add == t.n_del).all() and len(t) == 48
    for _, g in ev.sort_values("announce_date").groupby(["etf", "stock_id"]):
        assert not (g.side == g.side.shift()).any()          # 不得連續兩次新增或刪除
    assert not ev.duplicated(["event_id", "stock_id"]).any()
    assert ev.stock_name.str.fullmatch(r"[^\d%（）()、：]+").all()


def test_L_follows_notice(built):
    """2018-12-22 為週六補行交易日；公告寫 12-21 收盤後生效，L 以公告為準。"""
    _, rv, _ = built
    assert str(rv.set_index("event_id").loc["0050_2018Q4"].last_forced_date) == "2018-12-21"
