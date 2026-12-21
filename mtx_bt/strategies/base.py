"""策略基底類別。

新增策略的步驟：
1. 繼承 Strategy，設定 name、timeframe、intraday、default_params、param_grid。
2. prepare(df, store)：一次算好所有指標（向量化），存成 numpy 陣列。
3. on_bar(i, pos, entry_price, entry_i)：第 i 根收盤後呼叫，回傳 (目標部位, 停損價)。
   目標部位 1 多 / -1 空 / 0 空手；停損價用 NaN 表示不設。
   - 從空手進場時，停損價會跟著委託一起送出。
   - 持倉中回傳的停損價會更新場內停損（用來做移動停損），回傳 NaN 則維持原停損。
4. （選用）indicators(df)：回傳網站 K 線圖要疊加的指標。
5. 在 strategies/__init__.py 的 REGISTRY 註冊。
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

NAN = float("nan")


class Strategy:
    name: str = "base"
    timeframe: str = "5min"
    intraday: bool = False
    default_params: dict[str, Any] = {}
    param_grid: dict[str, list] = {}

    def __init__(self, params: dict | None = None):
        self.params = {**self.default_params, **(params or {})}
        if "timeframe" in self.params:
            self.timeframe = self.params["timeframe"]
        self.p = self.params

    # 子類別覆寫 -------------------------------------------------------------
    def prepare(self, df: pd.DataFrame, store=None) -> None:
        raise NotImplementedError

    def on_bar(self, i: int, pos: int, entry_price: float, entry_i: int) -> tuple[int, float]:
        raise NotImplementedError

    def indicators(self, df: pd.DataFrame) -> dict | None:
        """網站 K 線圖要畫的指標（在 prepare 之後呼叫，df 與 prepare 用的相同）。

        回傳 {"price": [線...], "sub": {"title": str, "lines": [線...], "levels": [數值...]}}，
        線 = {"name": 顯示名稱, "values": 與 df 等長的序列, "color": 1~3, "dash": bool, "kind": "line"|"hist"}。
        price 區的線畫在 K 棒上（調整後價格，輸出時會換回原始價）；sub 區畫在 K 線下方的副圖。
        """
        return None

    def valid_params(self, params: dict) -> bool:
        """過濾不合理的參數組（例如短均線 >= 長均線）。"""
        return True

    # 工具 -------------------------------------------------------------------
    @classmethod
    def grid(cls, max_combos: int | None = None, seed: int = 0) -> list[dict]:
        keys = list(cls.param_grid)
        combos = [{**cls.default_params, **dict(zip(keys, v))}
                  for v in itertools.product(*(cls.param_grid[k] for k in keys))] if keys else [dict(cls.default_params)]
        combos = [c for c in combos if cls(c).valid_params(c)]
        if max_combos and len(combos) > max_combos:
            rng = np.random.default_rng(seed)
            idx = sorted(rng.choice(len(combos), max_combos, replace=False))
            combos = [combos[i] for i in idx]
        return combos

    @staticmethod
    def arr(x) -> list:
        """轉成 Python list，逐根存取比 numpy 快。"""
        return np.asarray(x, dtype=float).tolist()
