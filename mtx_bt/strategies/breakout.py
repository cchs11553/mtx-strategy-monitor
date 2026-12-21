"""突破類當沖策略：ORB 開盤區間突破、Dual Thrust。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .base import NAN, Strategy


class ORB(Strategy):
    """3. ORB 開盤區間突破（當沖）：記錄日盤開盤後前 N 分鐘的高低點，
    之後收盤突破高點做多、跌破低點放空，每日最多一次，收盤前強制平倉（引擎處理）。
    停損：range=區間另一端，mid=區間中點。只在日盤交易。"""
    name = "orb"
    timeframe = "5min"
    intraday = True
    default_params = {"or_minutes": 30, "stop_mode": "range", "last_entry": "12:30", "allow_short": True}
    param_grid = {"or_minutes": [15, 30, 60], "stop_mode": ["range", "mid"], "last_entry": ["11:00", "12:30"]}

    def prepare(self, df, store=None):
        p = self.p
        start = df["trading_date"] + pd.Timedelta(hours=8, minutes=45)
        mins = (df["datetime"] - start).dt.total_seconds() / 60
        is_day = df["session"].isin(["D"]).to_numpy() | (df["session"] == "ALL").to_numpy()
        in_or = (mins < p["or_minutes"]) & is_day
        sid = df["session_id"]
        # OR 區間內的 K 棒全部早於可交易 K 棒，因此對整段時段取 max/min 不會產生未來函數
        self.or_hi = self.arr(df["high"].where(in_or).groupby(sid).transform("max"))
        self.or_lo = self.arr(df["low"].where(in_or).groupby(sid).transform("min"))
        hh, mm = map(int, p["last_entry"].split(":"))
        tod = df["datetime"] - df["datetime"].dt.normalize()
        # 以 K 棒「收盤時間」判斷：起始時間 + 週期
        bar_len = pd.Timedelta(self.timeframe)
        self.eligible = ((mins >= p["or_minutes"]) & is_day &
                         (tod + bar_len <= pd.Timedelta(hours=hh, minutes=mm))).tolist()
        self.sid = sid.tolist()
        self.c = self.arr(df["close"])
        self._traded = -1

    def indicators(self, df):
        return {"price": [
            {"name": f"開盤{self.p['or_minutes']}分高點", "values": self.or_hi, "color": 1, "dash": False, "seg": True},
            {"name": f"開盤{self.p['or_minutes']}分低點", "values": self.or_lo, "color": 2, "dash": False, "seg": True},
        ]}

    def on_bar(self, i, pos, entry_price, entry_i):
        if pos != 0:
            return pos, NAN
        if not self.eligible[i] or self._traded == self.sid[i]:
            return 0, NAN
        c, hi, lo = self.c[i], self.or_hi[i], self.or_lo[i]
        if hi != hi:
            return 0, NAN
        stop_long = lo if self.p["stop_mode"] == "range" else (hi + lo) / 2
        stop_short = hi if self.p["stop_mode"] == "range" else (hi + lo) / 2
        if c > hi:
            self._traded = self.sid[i]
            return 1, stop_long
        if self.p["allow_short"] and c < lo:
            self._traded = self.sid[i]
            return -1, stop_short
        return 0, NAN


class DualThrust(Strategy):
    """4. Dual Thrust：Range = max(HH-LC, HC-LL)（前 N 個交易日），
    上軌 = 當日開盤 + K1×Range、下軌 = 當日開盤 - K2×Range。
    收盤突破上軌做多、跌破下軌放空（可反手），收盤前強制平倉。"""
    name = "dual_thrust"
    timeframe = "5min"
    intraday = True
    default_params = {"n": 4, "k1": 0.5, "k2": 0.5, "stop_atr": 0.0, "atr_n": 14}
    param_grid = {"n": [2, 4, 6], "k1": [0.3, 0.5, 0.7], "k2": [0.3, 0.5, 0.7]}

    def prepare(self, df, store=None):
        p = self.p
        d = ind.daily_bars(df)
        hh = d["high"].rolling(p["n"]).max()
        hc = d["close"].rolling(p["n"]).max()
        lc = d["close"].rolling(p["n"]).min()
        ll = d["low"].rolling(p["n"]).min()
        rng = pd.concat([hh - lc, hc - ll], axis=1).max(axis=1)
        r = ind.map_prev_day(df, rng)                     # 只用到前一日為止的區間
        day_open = df.groupby("trading_date")["open"].transform("first").to_numpy()
        self.upper = (day_open + p["k1"] * r).tolist()
        self.lower = (day_open - p["k2"] * r).tolist()
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [
            {"name": f"上軌(K1={p['k1']})", "values": self.upper, "color": 1, "dash": False, "seg": True},
            {"name": f"下軌(K2={p['k2']})", "values": self.lower, "color": 2, "dash": False, "seg": True},
        ]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, up, lo = self.c[i], self.upper[i], self.lower[i]
        if up != up:
            return 0, NAN
        k, a = self.p["stop_atr"], self.atr[i]
        use_stop = k > 0 and a == a
        if c > up and pos != 1:
            return 1, (c - k * a) if use_stop else NAN
        if c < lo and pos != -1:
            return -1, (c + k * a) if use_stop else NAN
        return pos, NAN
