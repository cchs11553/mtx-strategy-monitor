"""回測引擎（逐根 K 棒事件驅動）。

撮合規則（避免未來函數）：
1. 策略只在第 i 根 K 棒「收盤後」被呼叫，只能看到 0..i 的資料。
2. 策略回傳的目標部位，在第 i+1 根 K 棒「開盤價」成交（多單加滑價、空單減滑價）。
3. 停損單是掛在場內的觸價單：第 i 根收盤時設定的停損價，從第 i+1 根開始盤中檢查；
   觸價時以停損價成交，若開盤就跳空穿越停損，則以開盤價成交，再扣滑價。
4. 當沖策略（intraday=True）：在每個時段最後一根 K 棒的開盤強制平倉，
   且倒數第二根之後不再開新倉。
5. 回測區間結束時，以最後一根收盤價平倉（標記 window_end）。
6. 持倉跨越換月時，額外收取一次轉倉成本（平舊倉 + 開新倉的手續費、期交稅與滑價）。

價格：引擎使用還原價計算損益點數（價差還原下點數與實際一致），期交稅用原始價計算，
交易明細記錄的是原始價（含滑價）。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..config import BacktestConfig, CostConfig
from ..data.loader import Frame
from .costs import CostModel
from .metrics import compute_metrics

NAN = float("nan")


def run_backtest(strategy, frame: Frame, start: pd.Timestamp | None = None,
                 end: pd.Timestamp | None = None, cost_cfg: CostConfig = CostConfig(),
                 bt_cfg: BacktestConfig = BacktestConfig(), adjust_method: str = "diff",
                 store=None, return_equity: bool = False, close_at_end: bool = True,
                 sizer=None) -> dict:
    """在 [start, end) 交易日區間內執行回測。

    指標可以使用區間之前的資料暖機（例如樣本外會借用樣本內資料計算均線），
    但只有區間內的 K 棒會產生交易與權益紀錄。

    close_at_end=False 用於模擬交易（前進測試）：最後一根不強制平倉，
    改為回傳 open_position（目前持倉、停損、未實現損益）與 pending_order（下一根開盤要執行的委託）。

    sizer(equity, raw_price, stop_points) -> 口數：進場當下依權益決定口數（None = 固定 bt_cfg.contracts 口）。
    口數為 0 時放棄該次進場。
    """
    df = frame.df
    td = df["trading_date"].values
    lo = 0 if start is None else int(np.searchsorted(td, np.datetime64(start), side="left"))
    hi = len(df) if end is None else int(np.searchsorted(td, np.datetime64(end), side="left"))
    if hi - lo < 2:
        raise ValueError("回測區間資料不足")
    # 區間之後的資料完全不給策略看（樣本內跑格點時不會碰到樣本外）
    df = df.iloc[:hi]
    strategy.prepare(df, store)

    O = df["open"].tolist(); H = df["high"].tolist(); L = df["low"].tolist(); C = df["close"].tolist()
    RC = df["raw_close"].tolist()
    contract = df["contract"].tolist()
    times = df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
    sess_last = df["session_last"].tolist()
    intraday = bool(getattr(strategy, "intraday", False))

    cost = CostModel(cost_cfg, 1)            # 每口成本，再乘以口數
    pv1 = cost_cfg.point_value
    if sizer is None:
        sizer = lambda equity, price, stop_pts: bt_cfg.contracts
    slip = cost.slip()
    ratio_mode = adjust_method == "ratio"

    def to_raw(i: int, px: float) -> float:
        if ratio_mode:
            return px * RC[i] / C[i]
        return px - (C[i] - RC[i])

    trades: list[dict] = []
    pos = 0
    entry_px = entry_raw = 0.0
    entry_i = -1
    entry_time = ""
    trade_cost = 0.0
    roll_slip = 0.0
    scale = 1.0
    qty = 0
    pv = 0.0
    stop = NAN
    pending = None          # (target, stop)
    realized = 0.0
    eq = np.empty(hi - lo)

    def close_pos(i: int, px: float, reason: str) -> None:
        nonlocal pos, realized, stop, trade_cost, roll_slip
        fill = px - slip * pos
        raw = to_raw(i, fill)
        fee_tax = trade_cost + cost.side_cost(raw) * qty
        pnl = (fill - entry_px) * pos * scale * pv - fee_tax - roll_slip
        realized += pnl
        trades.append({"entry_time": entry_time, "exit_time": times[i], "direction": pos,
                       "entry_price": round(entry_raw, 2), "exit_price": round(raw, 2),
                       "pnl": round(pnl, 2), "fee_tax": round(fee_tax, 2), "exit_reason": reason,
                       "qty": qty, "bars_held": i - entry_i})
        pos = 0
        stop = NAN
        trade_cost = roll_slip = 0.0

    def open_pos(i: int, direction: int, new_stop: float) -> None:
        nonlocal pos, entry_px, entry_raw, entry_i, entry_time, trade_cost, stop, scale, qty, pv
        px = O[i] + slip * direction
        raw_px = to_raw(i, px)
        stop_pts = abs(px - new_stop) if new_stop == new_stop else None
        n = int(sizer(bt_cfg.initial_capital + realized, raw_px, stop_pts))
        if n <= 0:
            return
        qty, pv = n, pv1 * n
        pos = direction
        entry_px = px
        entry_raw = raw_px
        entry_i = i
        entry_time = times[i]
        trade_cost = cost.side_cost(entry_raw) * qty
        scale = (RC[i] / C[i]) if ratio_mode else 1.0
        stop = new_stop

    for i in range(lo, hi):
        # --- 換月轉倉成本
        if pos and i > 0 and contract[i] != contract[i - 1]:
            trade_cost += (cost.side_cost(RC[i - 1]) + cost.side_cost(to_raw(i, O[i]))) * qty
            roll_slip += 2 * slip * pv

        # --- 1. 上一根收盤產生的委託，在本根開盤成交
        if pending is not None:
            tgt, new_stop = pending
            pending = None
            if tgt != pos:
                if pos != 0:
                    close_pos(i, O[i], "signal")
                if tgt != 0:
                    open_pos(i, tgt, new_stop)

        # --- 2. 盤中停損（含進場當根）
        if pos == 1 and stop == stop and L[i] <= stop:
            close_pos(i, min(O[i], stop), "stop")
        elif pos == -1 and stop == stop and H[i] >= stop:
            close_pos(i, max(O[i], stop), "stop")

        # --- 3. 區間結束 / 時段結束的強制平倉（以收盤價）
        if i == hi - 1 and close_at_end:
            if pos:
                close_pos(i, C[i], "window_end")
            eq[i - lo] = realized
            break
        if i == hi - 1:
            if intraday and sess_last[i] and pos:
                close_pos(i, C[i], "session_end")
            tgt, new_stop = strategy.on_bar(i, pos, entry_px, entry_i)
            if intraday and sess_last[i]:
                tgt = 0
            if tgt != pos:
                pending = (tgt, new_stop)
            elif pos and new_stop == new_stop:
                stop = new_stop
            eq[i - lo] = realized + ((C[i] - entry_px) * pos * scale * pv if pos else 0.0)
            break
        if intraday and sess_last[i] and pos:
            close_pos(i, C[i], "session_end")

        # --- 4. 收盤後呼叫策略
        tgt, new_stop = strategy.on_bar(i, pos, entry_px, entry_i)
        if intraday and (sess_last[i] or sess_last[i + 1]):
            tgt = 0                     # 下一根是時段最後一根 → 在其開盤平倉、不開新倉
        if tgt != pos:
            pending = (tgt, new_stop)
        elif pos and new_stop == new_stop:
            stop = new_stop             # 移動停損：從下一根開始生效

        eq[i - lo] = realized + ((C[i] - entry_px) * pos * scale * pv if pos else 0.0)

    # 每個交易日最後一根的權益
    tdl = td[lo:hi]
    last_of_day = np.r_[tdl[1:] != tdl[:-1], True]
    daily_eq = eq[last_of_day]

    metrics = compute_metrics(trades, daily_eq, bt_cfg.initial_capital,
                              bt_cfg.annualization, bt_cfg.risk_free)
    out = {"trades": trades, "metrics": metrics,
           "period_start": str(pd.Timestamp(tdl[0]).date()),
           "period_end": str(pd.Timestamp(tdl[-1]).date())}
    if not close_at_end:
        out["open_position"] = None if not pos else {
            "direction": pos, "qty": qty, "entry_time": entry_time, "entry_price": round(entry_raw, 2),
            "stop": None if stop != stop else round(to_raw(hi - 1, stop), 2),
            "last_price": RC[hi - 1],
            "unrealized": round((C[hi - 1] - entry_px) * pos * scale * pv - trade_cost - roll_slip, 2)}
        out["pending_order"] = None if pending is None else {
            "target": pending[0],
            "stop": None if pending[1] != pending[1] else round(to_raw(hi - 1, pending[1]), 2)}
        out["last_bar"] = times[hi - 1]
    if return_equity:
        out["daily_equity"] = pd.Series(daily_eq, index=pd.to_datetime(tdl[last_of_day]))
    return out
