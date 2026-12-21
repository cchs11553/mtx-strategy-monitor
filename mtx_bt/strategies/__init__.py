"""策略註冊表：名稱 → 類別。新增策略後在這裡登記即可被並行執行器使用。"""
from .breakout import ORB, DualThrust
from .flow import InstitutionalFlow
from .reversion import BollingerMR, RSIReversal, VWAPDeviation
from .trend import ADXRegime, MACDEMA, MACrossFilter, Turtle

# 依規格排序
REGISTRY = {cls.name: cls for cls in [
    Turtle,             # 1
    MACrossFilter,      # 2
    ORB,                # 3
    DualThrust,         # 4
    BollingerMR,        # 5
    MACDEMA,            # 6
    InstitutionalFlow,  # 7
    ADXRegime,          # 8
    RSIReversal,        # 9
    VWAPDeviation,      # 10
]}


def get(name: str):
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"未知策略 {name}，可用: {list(REGISTRY)}") from None
