"""核心單元測試：python -m unittest discover -s tests -v"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mtx_bt import strategies
from mtx_bt.config import BacktestConfig, CostConfig
from mtx_bt.data.continuous import adjust
from mtx_bt.data.loader import DataStore, Frame, assign_sessions, to_frame
from mtx_bt.data.mock_generator import build_mock_db
from mtx_bt.engine.backtester import run_backtest
from mtx_bt.engine.costs import CostModel
from mtx_bt.strategies.base import NAN, Strategy


def make_frame(opens, highs=None, lows=None, closes=None, day_len=None, start="2024-01-02 08:45"):
    n = len(opens)
    closes = closes or opens
    highs = highs or [max(o, c) for o, c in zip(opens, closes)]
    lows = lows or [min(o, c) for o, c in zip(opens, closes)]
    day_len = day_len or n
    times, tds = [], []
    d0 = pd.Timestamp(start)
    for i in range(n):
        day, k = divmod(i, day_len)
        t = d0 + pd.Timedelta(days=day) + pd.Timedelta(minutes=5 * k)
        times.append(t)
        tds.append(t.normalize())
    bars = pd.DataFrame({"datetime": times, "open": opens, "high": highs, "low": lows, "close": closes,
                         "adj_open": opens, "adj_high": highs, "adj_low": lows, "adj_close": closes,
                         "volume": 1.0, "contract": "C1", "trading_date": tds, "session": "D"})
    return to_frame(bars, "5min")


class Scripted(Strategy):
    """依腳本在指定 K 棒收盤送出目標部位。"""
    name = "scripted"
    timeframe = "5min"

    def __init__(self, script, stops=None, intraday=False):
        super().__init__({})
        self.script, self.stops, self.intraday = script, stops or {}, intraday

    def prepare(self, df, store=None):
        pass

    def on_bar(self, i, pos, entry_price, entry_i):
        return self.script.get(i, pos), self.stops.get(i, NAN)


NO_COST = CostConfig(fee_per_side=0, slippage_points=0, tax_rate=0)


class TestCosts(unittest.TestCase):
    def test_tax_and_fee(self):
        c = CostModel(CostConfig())
        # 20000 點 × 50 元 × 0.00002 = 20 元
        self.assertEqual(c.tax(20000), 20.0)
        self.assertEqual(c.tax(22_510), 23.0)        # 22.51 → 四捨五入 23
        self.assertEqual(c.side_cost(20000), 45.0)

    def test_round_trip_cost(self):
        f = make_frame([20000, 20000, 20010, 20020, 20030, 20040])
        r = run_backtest(Scripted({1: 1, 3: 0}), f)
        t = r["trades"][0]
        # 進場：bar2 開盤 20010 + 1 點滑價；出場：bar4 開盤 20030 - 1 點滑價
        self.assertEqual(t["entry_price"], 20011)
        self.assertEqual(t["exit_price"], 20029)
        self.assertEqual(t["fee_tax"], 25 + 20 + 25 + 20)
        self.assertAlmostEqual(t["pnl"], 18 * 50 - 90)


class TestExecution(unittest.TestCase):
    def test_next_bar_open(self):
        f = make_frame([100, 101, 102, 103, 104, 105])
        r = run_backtest(Scripted({2: 1, 4: 0}), f, cost_cfg=NO_COST)
        t = r["trades"][0]
        self.assertEqual(t["entry_time"], str(f.df["datetime"][3]))
        self.assertEqual(t["entry_price"], 103)
        self.assertEqual(t["exit_price"], 105)
        self.assertEqual(t["exit_reason"], "signal")

    def test_reverse_makes_two_trades(self):
        f = make_frame([100, 101, 102, 103, 104, 105, 106])
        r = run_backtest(Scripted({1: 1, 3: -1, 5: 0}), f, cost_cfg=NO_COST)
        self.assertEqual([t["direction"] for t in r["trades"]], [1, -1])
        self.assertEqual(r["trades"][0]["exit_price"], 104)
        self.assertEqual(r["trades"][1]["entry_price"], 104)

    def test_stop_intrabar_and_gap(self):
        # 停損 95：bar3 盤中最低 94 → 以 95 成交
        f = make_frame([100, 100, 100, 99, 99], lows=[100, 100, 100, 94, 99], closes=[100, 100, 100, 99, 99])
        r = run_backtest(Scripted({1: 1}, {1: 95.0}), f, cost_cfg=NO_COST)
        self.assertEqual(r["trades"][0]["exit_price"], 95)
        self.assertEqual(r["trades"][0]["exit_reason"], "stop")
        # 跳空開在 90（低於停損）→ 以開盤價 90 成交
        f = make_frame([100, 100, 100, 90, 90], closes=[100, 100, 100, 90, 90])
        r = run_backtest(Scripted({1: 1}, {1: 95.0}), f, cost_cfg=NO_COST)
        self.assertEqual(r["trades"][0]["exit_price"], 90)

    def test_intraday_forced_exit(self):
        # 每日 5 根；第 0 根收盤做多 → 第 1 根開盤進場，第 4 根（時段最後一根）開盤強制平倉
        f = make_frame(list(range(100, 110)), day_len=5)
        r = run_backtest(Scripted({0: 1}, intraday=True), f, cost_cfg=NO_COST)
        t = r["trades"][0]
        self.assertEqual(t["entry_price"], 101)
        self.assertEqual(t["exit_price"], 104)
        self.assertEqual(t["exit_time"], str(f.df["datetime"][4]))
        # 第 3 根收盤之後不能開新倉
        r = run_backtest(Scripted({3: 1}, intraday=True), f, cost_cfg=NO_COST)
        self.assertEqual(len(r["trades"]), 0)


class TestData(unittest.TestCase):
    def test_night_session_trading_date(self):
        df = pd.DataFrame({"datetime": pd.to_datetime([
            "2024-01-05 13:00", "2024-01-05 15:00", "2024-01-06 02:00", "2024-01-08 08:45"]),
            "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1, "contract": "C"})
        out = assign_sessions(df)
        # 週五夜盤與週六凌晨都屬於下週一
        self.assertEqual(list(out["session"]), ["D", "N", "N", "D"])
        self.assertEqual(list(out["trading_date"].dt.strftime("%m-%d")), ["01-05", "01-08", "01-08", "01-08"])

    def test_back_adjust_diff(self):
        df = pd.DataFrame({"datetime": pd.date_range("2024-01-02 09:00", periods=4, freq="min"),
                           "open": [100, 101, 152, 153], "high": [100, 101, 152, 153],
                           "low": [100, 101, 152, 153], "close": [101, 102, 153, 154],
                           "contract": ["A", "A", "B", "B"]})
        rolls = pd.DataFrame({"roll_datetime": [df["datetime"][2]], "old_contract": ["A"],
                              "new_contract": ["B"], "price_gap": [50.0]})
        out = adjust(df, "diff", rolls)
        self.assertEqual(list(out["adj_close"]), [151, 152, 153, 154])   # 新合約不動、舊合約 +50
        out = adjust(df, "ratio", rolls)
        self.assertAlmostEqual(out["adj_close"][3], 154)


class TestNoLookahead(unittest.TestCase):
    """截斷未來資料後，截斷點之前已完成的交易必須完全相同。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.db = os.path.join(cls.tmp, "t.db")
        build_mock_db(cls.db, "2022-01-03", "2023-06-30", seed=1)
        cls.store = DataStore(cls.db)

    def test_all_strategies(self):
        for name, cls in strategies.REGISTRY.items():
            with self.subTest(strategy=name):
                s_full = cls()
                frame = self.store.frame(s_full.timeframe)
                full = run_backtest(s_full, frame, store=self.store)["trades"]
                df = frame.df
                k = int(len(df) * 0.6)
                cut = Frame(df.iloc[:k].copy(), frame.timeframe)
                part = run_backtest(cls(), cut, store=self.store)["trades"]
                last = str(df["datetime"].iloc[k - 1])
                a = [t for t in part if t["exit_reason"] != "window_end" and t["exit_time"] < last]
                b = [t for t in full if t["exit_time"] < last]
                self.assertGreater(len(b), 0, f"{name} 沒有交易，無法驗證")
                self.assertEqual(a, b, f"{name} 的交易受未來資料影響")


if __name__ == "__main__":
    unittest.main()
