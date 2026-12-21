"""趨勢類策略：海龜、雙均線 + 大週期濾網、MACD + EMA 共振、ADX 趨勢強度切換。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .base import NAN, Strategy


class Turtle(Strategy):
    """1. 海龜交易法則：收盤突破前 N 日高點做多、跌破前 M 日低點出場，ATR 固定停損。
    （預設也做空：跌破前 N 日低點放空、突破前 M 日高點回補。）"""
    name = "turtle"
    timeframe = "D"
    default_params = {"entry_n": 20, "exit_m": 10, "atr_n": 20, "atr_k": 2.0, "allow_short": True}
    param_grid = {"entry_n": [20, 40, 55], "exit_m": [10, 20], "atr_k": [2.0, 3.0]}

    def valid_params(self, p):
        return p["exit_m"] < p["entry_n"]

    def prepare(self, df, store=None):
        p = self.p
        self.c = self.arr(df["close"])
        self.hh = self.arr(df["high"].rolling(p["entry_n"]).max().shift(1))
        self.ll = self.arr(df["low"].rolling(p["entry_n"]).min().shift(1))
        self.exit_lo = self.arr(df["low"].rolling(p["exit_m"]).min().shift(1))
        self.exit_hi = self.arr(df["high"].rolling(p["exit_m"]).max().shift(1))
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [
            {"name": f"{p['entry_n']}日高點", "values": self.hh, "color": 1, "dash": False},
            {"name": f"{p['entry_n']}日低點", "values": self.ll, "color": 1, "dash": False},
            {"name": f"{p['exit_m']}日出場高", "values": self.exit_hi, "color": 2, "dash": True},
            {"name": f"{p['exit_m']}日出場低", "values": self.exit_lo, "color": 2, "dash": True},
        ]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, a = self.c[i], self.atr[i]
        if a != a:
            return 0, NAN
        if pos == 0:
            if c > self.hh[i]:
                return 1, c - self.p["atr_k"] * a
            if self.p["allow_short"] and c < self.ll[i]:
                return -1, c + self.p["atr_k"] * a
            return 0, NAN
        if pos == 1:
            return (0, NAN) if c < self.exit_lo[i] else (1, NAN)
        return (0, NAN) if c > self.exit_hi[i] else (-1, NAN)


class MACrossFilter(Strategy):
    """2. 雙均線交叉 + 大週期濾網：短/長 EMA 交叉進場，僅順著「前一日日線 EMA」方向交易，
    ATR 移動停損（只往有利方向移動）。"""
    name = "ma_cross_filter"
    timeframe = "60min"
    default_params = {"fast": 10, "slow": 30, "trend_days": 60, "atr_n": 14, "trail_atr": 3.0}
    param_grid = {"fast": [5, 10, 20], "slow": [30, 60, 120], "trend_days": [20, 60], "trail_atr": [2.0, 3.0, 4.0]}

    def valid_params(self, p):
        return p["fast"] < p["slow"]

    def prepare(self, df, store=None):
        p = self.p
        f, s = ind.ema(df["close"], p["fast"]), ind.ema(df["close"], p["slow"])
        d = ind.daily_bars(df)
        d_ema = ind.ema(d["close"], p["trend_days"])
        # 前一交易日的日線收盤與日線 EMA（當日尚未收盤，不能用）
        prev_close = ind.map_prev_day(df, d["close"])
        prev_ema = ind.map_prev_day(df, d_ema)
        self.trend = np.where(prev_close > prev_ema, 1, np.where(prev_close < prev_ema, -1, 0)).tolist()
        self.up = ind.crossed_above(f, s).tolist()
        self.dn = ind.crossed_below(f, s).tolist()
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))
        self._ext = NAN
        self._stop = NAN

    def indicators(self, df):
        p = self.p
        d = ind.daily_bars(df)
        return {"price": [
            {"name": f"EMA{p['fast']}", "values": ind.ema(df["close"], p["fast"]), "color": 1, "dash": False},
            {"name": f"EMA{p['slow']}", "values": ind.ema(df["close"], p["slow"]), "color": 2, "dash": False},
            {"name": f"前日 日線EMA{p['trend_days']}", "values": ind.map_prev_day(df, ind.ema(d["close"], p["trend_days"])),
             "color": 3, "dash": True},
        ]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, a, k = self.c[i], self.atr[i], self.p["trail_atr"]
        if a != a:
            return 0, NAN
        if pos == 0:
            self._ext = NAN
            if self.up[i] and self.trend[i] == 1:
                self._stop = c - k * a
                return 1, self._stop
            if self.dn[i] and self.trend[i] == -1:
                self._stop = c + k * a
                return -1, self._stop
            return 0, NAN
        if pos == 1:
            if self.dn[i]:
                return 0, NAN
            self._ext = c if self._ext != self._ext else max(self._ext, c)
            self._stop = max(self._stop, self._ext - k * a) if self._stop == self._stop else self._ext - k * a
            return 1, self._stop
        if self.up[i]:
            return 0, NAN
        self._ext = c if self._ext != self._ext else min(self._ext, c)
        self._stop = min(self._stop, self._ext + k * a) if self._stop == self._stop else self._ext + k * a
        return -1, self._stop


class MACDEMA(Strategy):
    """6. MACD + EMA 共振：價格在長 EMA 之上且 MACD 柱狀體由負轉正 → 做多；反之放空。
    柱狀體反向翻轉時出場，另設 ATR 停損。"""
    name = "macd_ema"
    timeframe = "60min"
    default_params = {"fast": 12, "slow": 26, "signal": 9, "trend": 100, "atr_n": 14, "stop_atr": 3.0}
    param_grid = {"fast": [8, 12], "trend": [50, 100, 200], "stop_atr": [2.0, 3.0], "signal": [9]}

    def valid_params(self, p):
        return p["fast"] < p["slow"]

    def prepare(self, df, store=None):
        p = self.p
        _, _, hist = ind.macd(df["close"], p["fast"], p["slow"], p["signal"])
        self.hist_up = ind.crossed_above(hist, 0.0).tolist()
        self.hist_dn = ind.crossed_below(hist, 0.0).tolist()
        self.hist = self.arr(hist)
        self.trend = self.arr(ind.ema(df["close"], p["trend"]))
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        m, sig, hist = ind.macd(df["close"], p["fast"], p["slow"], p["signal"])
        return {"price": [{"name": f"EMA{p['trend']}", "values": self.trend, "color": 1, "dash": False}],
                "sub": {"title": f"MACD({p['fast']},{p['slow']},{p['signal']})", "levels": [0],
                        "lines": [{"name": "柱狀體", "values": hist, "kind": "hist"},
                                  {"name": "MACD", "values": m, "color": 1, "dash": False},
                                  {"name": "訊號線", "values": sig, "color": 2, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, t, a = self.c[i], self.trend[i], self.atr[i]
        if t != t or a != a:
            return 0, NAN
        k = self.p["stop_atr"]
        long_sig = self.hist_up[i] and c > t
        short_sig = self.hist_dn[i] and c < t
        if pos == 0:
            if long_sig:
                return 1, c - k * a
            if short_sig:
                return -1, c + k * a
            return 0, NAN
        if pos == 1:
            if short_sig:
                return -1, c + k * a
            return (0, NAN) if self.hist[i] < 0 else (1, NAN)
        if long_sig:
            return 1, c - k * a
        return (0, NAN) if self.hist[i] > 0 else (-1, NAN)


class ADXRegime(Strategy):
    """8. ADX 趨勢強度切換：
    * ADX > trend_th：趨勢模式，依 +DI / -DI 方向順勢持有。
    * ADX < range_th：盤整模式，布林通道均值回歸（觸下軌多、觸上軌空、回中軌出場）。
    * 介於兩者之間：不開新倉，既有部位照原模式管理。
    模式改變時（趨勢 → 盤整或反之）平掉原模式的部位。"""
    name = "adx_regime"
    timeframe = "60min"
    default_params = {"adx_n": 14, "trend_th": 25.0, "range_th": 20.0, "bb_n": 20, "bb_k": 2.0,
                      "atr_n": 14, "stop_atr": 2.5}
    param_grid = {"adx_n": [14, 20], "trend_th": [25.0, 30.0], "bb_k": [2.0, 2.5], "stop_atr": [2.0, 3.0]}

    def valid_params(self, p):
        return p["range_th"] < p["trend_th"]

    def prepare(self, df, store=None):
        p = self.p
        a, pdi, mdi = ind.adx(df, p["adx_n"])
        mid, up, lo = ind.bollinger(df["close"], p["bb_n"], p["bb_k"])
        self.adx, self.pdi, self.mdi = self.arr(a), self.arr(pdi), self.arr(mdi)
        self.mid, self.up, self.lo = self.arr(mid), self.arr(up), self.arr(lo)
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))
        self.mode = None

    def indicators(self, df):
        p = self.p
        return {"price": [
            {"name": f"布林上軌({p['bb_n']},{p['bb_k']})", "values": self.up, "color": 1, "dash": True},
            {"name": "布林中軌", "values": self.mid, "color": 1, "dash": False},
            {"name": "布林下軌", "values": self.lo, "color": 1, "dash": True},
        ], "sub": {"title": f"ADX({p['adx_n']})", "levels": [p["range_th"], p["trend_th"]],
                   "lines": [{"name": "ADX", "values": self.adx, "color": 3, "dash": False},
                             {"name": "+DI", "values": self.pdi, "color": 1, "dash": False},
                             {"name": "-DI", "values": self.mdi, "color": 2, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        adx, c, a = self.adx[i], self.c[i], self.atr[i]
        if adx != adx or a != a or self.mid[i] != self.mid[i]:
            return 0, NAN
        p, k = self.p, self.p["stop_atr"]
        trending, ranging = adx > p["trend_th"], adx < p["range_th"]
        bull = self.pdi[i] > self.mdi[i]

        if pos != 0 and self.mode == "trend":
            if ranging:
                pos = 0                       # 趨勢消失 → 平倉，下面依盤整邏輯判斷是否反手
            elif (pos == 1 and not bull) or (pos == -1 and bull):
                pos = 0
            else:
                return pos, NAN
        elif pos != 0 and self.mode == "range":
            if trending:
                pos = 0
            elif (pos == 1 and c >= self.mid[i]) or (pos == -1 and c <= self.mid[i]):
                return 0, NAN
            else:
                return pos, NAN

        # 空手（或剛平倉）時的進場判斷
        if trending:
            self.mode = "trend"
            return (1, c - k * a) if bull else (-1, c + k * a)
        if ranging:
            if c < self.lo[i]:
                self.mode = "range"
                return 1, c - k * a
            if c > self.up[i]:
                self.mode = "range"
                return -1, c + k * a
        return 0, NAN
