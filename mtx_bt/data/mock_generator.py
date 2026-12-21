"""模擬小台 1 分 K 產生器：用來在匯入真實 CSV 之前跑通整個流程。

特性：
* 日盤 08:45–13:45（每日 300 根），可選夜盤 15:00–05:00（每晚 840 根）。
* 行情在「趨勢 / 盤整」兩種狀態間切換：趨勢期有漂移，盤整期報酬負自相關（均值回歸）。
* 盤中波動與成交量呈 U 型（開收盤大、午盤小），夜盤波動較低。
* 每月第三個週三結算換月，各合約有不同正逆價差，換月時會產生真實的跳空，
  並把精確的換月價差寫入 mtx_rollover，用來測試連續合約還原。
* 選配產生三大法人籌碼資料（只是隨機遊走 + 跟隨行情，沒有預測力）。

注意：模擬資料本質是隨機漫步，任何策略在上面跑出的績效都不代表真實市場。
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import db as dbmod
from .continuous import adjust
from .loader import assign_sessions


def third_wednesday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (2 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 14)


def contract_for(day: pd.Timestamp) -> str:
    """結算日（含）之前交易近月，結算日之後換到次月。"""
    tw = third_wednesday(day.year, day.month)
    if day <= tw:
        return f"{day.year}{day.month:02d}"
    nxt = day + pd.offsets.MonthBegin(1)
    return f"{nxt.year}{nxt.month:02d}"


def _u_shape(n: int, edge: float = 2.2) -> np.ndarray:
    x = np.linspace(-1, 1, n)
    s = 1 + (edge - 1) * x ** 2
    return s / np.sqrt((s ** 2).mean())        # 正規化：整段的總變異數不受形狀影響


def generate(start: str = "2019-01-02", end: str = "2025-12-31", start_price: float = 10_000.0,
             include_night: bool = False, seed: int = 42, annual_vol: float = 0.18,
             holiday_prob: float = 0.03) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳 (kline_df, rollover_df)。kline_df 為原始（未還原）價格。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    days = days[rng.random(len(days)) > holiday_prob]       # 隨機挖掉少數國定假日

    n_day, n_night = 300, 840
    minute_vol = annual_vol / np.sqrt(252 * (n_day + (n_night * 0.5 if include_night else 0)))
    day_shape = _u_shape(n_day)
    night_shape = _u_shape(n_night, 1.6) * 0.6

    contracts = sorted({contract_for(d) for d in days})
    basis = {c: float(rng.normal(-25, 35)) for c in contracts}  # 各合約相對現貨的價差

    regime, trend = 0, 0.0
    log_px = np.log(start_price)
    frames, rolls = [], []
    prev_contract = None
    for k, d in enumerate(days):
        # 狀態切換：平均約 15 個交易日換一次
        if rng.random() < 1 / 15:
            regime = rng.choice([0, 1], p=[0.55, 0.45])         # 0 盤整, 1 趨勢
            trend = rng.normal(0.0, 0.003) if regime == 1 else 0.0
        segs = []
        if include_night and k > 0:
            ns = pd.Timestamp(days[k - 1]) + pd.Timedelta(hours=15)
            segs.append((pd.date_range(ns, periods=n_night, freq="min"), night_shape, 0.5))
        ds = d + pd.Timedelta(hours=8, minutes=45)
        segs.append((pd.date_range(ds, periods=n_day, freq="min"), day_shape, 1.0))

        contract = contract_for(d)
        for times, shape, w in segs:
            n = len(times)
            log_px += rng.normal(0, minute_vol * 8)                       # 開盤跳空
            eps = rng.standard_normal(n) * minute_vol * shape
            if regime == 0:
                r = eps - 0.35 * np.r_[0.0, eps[:-1]]                     # 負自相關 → 均值回歸
            else:
                r = eps + 0.15 * np.r_[0.0, eps[:-1]] + trend * w / n_day
            path = log_px + np.cumsum(r)
            close_idx = np.exp(path)
            open_idx = np.exp(np.r_[log_px, path[:-1]])
            log_px = path[-1]
            b = basis[contract]
            o, c = open_idx + b, close_idx + b
            wick = np.abs(rng.normal(0, minute_vol * 0.6, (2, n))) * close_idx
            h = np.maximum(o, c) + wick[0]
            l = np.minimum(o, c) - wick[1]
            vol = np.maximum(1, (rng.lognormal(3.2, 0.5, n) * shape * (1 + 4 * abs(trend) * 100) * w)).round()
            frames.append(pd.DataFrame({
                "datetime": times, "open": o.round(), "high": h.round(), "low": l.round(),
                "close": c.round(), "volume": vol, "contract": contract,
            }))
        if prev_contract is not None and contract != prev_contract:
            rolls.append({"roll_datetime": segs[0][0][0], "old_contract": prev_contract,
                          "new_contract": contract,
                          "price_gap": round(basis[contract]) - round(basis[prev_contract])})
        prev_contract = contract

    kline = pd.concat(frames, ignore_index=True)
    kline["high"] = kline[["open", "high", "close"]].max(axis=1)
    kline["low"] = kline[["open", "low", "close"]].min(axis=1)
    return kline, pd.DataFrame(rolls)


def generate_institutional(kline: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """依日線產生模擬法人籌碼：外資淨未平倉口數跟隨行情（落後反應，非預測）。"""
    rng = np.random.default_rng(seed)
    daily = kline[kline["session"] == "D"].groupby("trading_date")["close"].last()
    ret = daily.pct_change().fillna(0).values
    oi = np.cumsum(rng.normal(0, 1500, len(ret)) + ret * 300_000)
    spot = rng.normal(0, 60, len(ret)) + ret * 8_000
    return pd.DataFrame({"trade_date": daily.index, "foreign_fut_oi_net": oi.round(),
                         "foreign_spot_net": spot.round(2)})


def build_mock_db(db_path: str, start: str = "2019-01-02", end: str = "2025-12-31",
                  include_night: bool = False, seed: int = 42, adjust_method: str = "diff",
                  with_institutional: bool = True) -> int:
    kline, rolls = generate(start, end, include_night=include_night, seed=seed)
    kline = assign_sessions(kline)
    dbmod.init_db(db_path)
    if len(rolls):
        dbmod.write_rollover(db_path, rolls)
    kline = adjust(kline, adjust_method, rolls)
    n = dbmod.upsert_kline(db_path, kline)
    if with_institutional:
        dbmod.write_institutional(db_path, generate_institutional(kline))
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="產生模擬小台 1 分 K 並寫入 SQLite")
    ap.add_argument("--db", default="mtx_backtest.db")
    ap.add_argument("--start", default="2019-01-02")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--night", action="store_true", help="同時產生夜盤")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print("寫入", build_mock_db(a.db, a.start, a.end, a.night, a.seed), "根 1 分 K")
