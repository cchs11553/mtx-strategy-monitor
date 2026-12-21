"""部位大小：依「資金分配比例」與「單筆風險上限」決定每次進場口數。

口數 = min( 權益 × 資金分配比例 ÷ 每口原始保證金,
            權益 × 單筆風險上限 ÷ (停損點數 + 來回滑價) ÷ 每點價值 ,
            最大口數 )

* 每口原始保證金 = 成交價 × 50 × margin_ratio。margin_ratio 依期交所公告換算
  （2026-12：小台原始保證金 175,250 元 ÷ (39,888 × 50) ≈ 8.8%），會隨指數水準等比例變動，
  回補較早的歷史資料時比固定金額合理。
* 沒有停損價的策略只受保證金比例限制。
* 權益用「初始資金 + 已實現損益」，也就是賺錢會加碼、虧錢會減碼（複利）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MarginSizer:
    alloc: float = 0.2              # 資金分配比例：最多拿多少比例的權益當原始保證金
    risk_pct: float = 0.02          # 單筆風險上限：打到停損最多虧權益的多少
    margin_ratio: float = 0.088     # 原始保證金 / 契約價值
    point_value: float = 50.0
    slippage_points: float = 1.0
    max_lots: int = 200

    def __call__(self, equity: float, price: float, stop_points: float | None) -> int:
        if equity <= 0 or price <= 0:
            return 0
        lots = math.floor(equity * self.alloc / (price * self.point_value * self.margin_ratio))
        if stop_points is not None and stop_points > 0 and self.risk_pct > 0:
            per_lot = (stop_points + 2 * self.slippage_points) * self.point_value
            lots = min(lots, math.floor(equity * self.risk_pct / per_lot))
        return max(0, min(lots, self.max_lots))
