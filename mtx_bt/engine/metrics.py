"""績效指標：勝率、賺賠比、MDD%、Sharpe、交易次數、淨損益。"""
from __future__ import annotations

import math

import numpy as np


def compute_metrics(trades: list[dict], daily_equity: np.ndarray, initial_capital: float,
                    annualization: int = 252, risk_free: float = 0.0) -> dict:
    """trades: 每筆含 pnl、fee_tax；daily_equity: 每個交易日收盤時的累積損益（元，不含本金）。

    * MDD%：權益 = 初始資金 + 累積損益（含未實現），回撤 / 前高。超過 100% 代表帳戶已爆倉。
    * Sharpe：日報酬（當日損益 / 前一日權益）的平均 ÷ 標準差 × √252。
    """
    pnl = np.array([t["pnl"] for t in trades], dtype=float)
    n = len(pnl)
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    # 沒有任何虧損交易時賺賠比無法定義，存成 NULL（查詢時請搭配 total_trades 判讀）
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None

    equity = initial_capital + np.asarray(daily_equity, dtype=float)
    if len(equity):
        equity = np.r_[initial_capital, equity]
        peak = np.maximum.accumulate(equity)
        dd = peak - equity
        mdd_amount = float(dd.max())
        mdd_pct = float((dd / peak).max() * 100)
        # 日報酬 = 當日損益 / 前一日權益（權益 <= 0 時改用初始資金，避免失真）
        prev = np.where(equity[:-1] > 0, equity[:-1], initial_capital)
        rets = np.diff(equity) / prev
        rf_daily = risk_free / annualization
        sd = rets.std(ddof=1) if len(rets) > 1 else 0.0
        sharpe = float((rets.mean() - rf_daily) / sd * math.sqrt(annualization)) if sd > 0 else 0.0
    else:
        mdd_amount = mdd_pct = sharpe = 0.0

    return {
        "win_rate": float(len(wins) / n * 100) if n else 0.0,
        "profit_factor": None if profit_factor is None else float(profit_factor),
        "mdd": mdd_pct,
        "mdd_amount": mdd_amount,
        "sharpe_ratio": sharpe,
        "total_trades": int(n),
        "net_profit": float(pnl.sum()) if n else 0.0,
        "total_cost": float(sum(t["fee_tax"] for t in trades)),
        "avg_trade": float(pnl.mean()) if n else 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }
