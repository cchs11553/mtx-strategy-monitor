"""交易成本計算：手續費、期交稅、滑價。"""
from __future__ import annotations

from ..config import CostConfig


class CostModel:
    def __init__(self, cfg: CostConfig, contracts: int = 1):
        self.cfg = cfg
        self.contracts = contracts

    def tax(self, raw_price: float) -> float:
        """期交稅 = 成交金額 × 稅率；成交金額 = 原始價格 × 契約乘數。每口每邊各算一次。"""
        t = raw_price * self.cfg.point_value * self.cfg.tax_rate
        if self.cfg.tax_round:
            t = float(int(t + 0.5))  # 四捨五入
        return t * self.contracts

    def fee(self) -> float:
        return self.cfg.fee_per_side * self.contracts

    def side_cost(self, raw_price: float) -> float:
        """單邊手續費 + 期交稅（元）。滑價另外反映在成交價上。"""
        return self.fee() + self.tax(raw_price)

    def slip(self) -> float:
        return self.cfg.slippage_points
