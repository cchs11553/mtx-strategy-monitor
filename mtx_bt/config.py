"""全域設定：契約規格、交易成本、資料切分與執行參數。

所有值都可以在 main.py 的命令列參數或程式中覆寫。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class CostConfig:
    point_value: float = 50.0        # 小台 1 點 = 50 元
    tax_rate: float = 0.00002        # 期交稅 十萬分之二，進出各算一次
    fee_per_side: float = 25.0       # 手續費（元 / 口 / 單邊）
    slippage_points: float = 1.0     # 滑價（點 / 單邊）
    tax_round: bool = True           # 期交稅四捨五入到整數元（實務上逐筆計算）

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 500_000.0   # 計算 MDD% 與報酬率的基準本金
    contracts: int = 1                   # 固定口數，不加碼
    annualization: int = 252             # Sharpe 年化天數
    risk_free: float = 0.0               # 年化無風險利率


@dataclass(frozen=True)
class SplitConfig:
    in_sample_ratio: float = 0.70        # 依「交易日」切分，前 70% 為樣本內
    in_sample_label: str = "in_sample_70"
    out_sample_label: str = "out_sample_30"


@dataclass(frozen=True)
class DataConfig:
    db_path: str = "mtx_backtest.db"
    include_night: bool = False          # False: 只用日盤 08:45–13:45
    adjust_method: str = "diff"          # diff=價差還原, ratio=比例還原, none=不還原


@dataclass
class RunConfig:
    workers: int = 0                     # 0 = os.cpu_count()
    min_trades_is: int = 30              # 樣本內交易數低於此值的參數組不得被選為最佳
    select_metric: str = "sharpe_ratio"  # 樣本內選參依據
    max_combos_per_strategy: int = 200   # 每個策略最多跑幾組參數（避免組合爆炸）
    save_is_trades: str = "selected"     # all / selected：樣本內是否保存全部逐筆交易
    strategies: list[str] = field(default_factory=list)  # 空 = 全部


# 台指期日盤 / 夜盤時間
DAY_SESSION = ("08:45", "13:45")
NIGHT_SESSION = ("15:00", "05:00")
