"""均值回歸類策略：布林通道、RSI 超買超賣、VWAP 偏離。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .base import NAN, Strategy


class BollingerMR(Strategy):
    """5. 布林通道均值回歸：收盤跌破下軌做多、突破上軌做空，回到中軌平倉，ATR 停損。"""
    name = "bollinger_mr"
    timeframe = "15min"
    default_params = {"n": 20, "k": 2.0, "atr_n": 14, "stop_atr": 2.5}
    param_grid = {"n": [20, 40], "k": [1.5, 2.0, 2.5], "stop_atr": [2.0, 3.0]}

    def prepare(self, df, store=None):
        mid, up, lo = ind.bollinger(df["close"], self.p["n"], self.p["k"])
        self.mid, self.up, self.lo = self.arr(mid), self.arr(up), self.arr(lo)
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, self.p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [
            {"name": f"布林上軌({p['n']},{p['k']})", "values": self.up, "color": 1, "dash": True},
            {"name": "布林中軌", "values": self.mid, "color": 1, "dash": False},
            {"name": "布林下軌", "values": self.lo, "color": 1, "dash": True},
        ]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, m, a = self.c[i], self.mid[i], self.atr[i]
        if m != m or a != a:
            return 0, NAN
        k = self.p["stop_atr"]
        if pos == 0:
            if c < self.lo[i]:
                return 1, c - k * a
            if c > self.up[i]:
                return -1, c + k * a
            return 0, NAN
        if pos == 1:
            return (0, NAN) if c >= m else (1, NAN)
        return (0, NAN) if c <= m else (-1, NAN)


class RSIReversal(Strategy):
    """9. RSI 超買超賣反轉：RSI 由超賣區向上穿越 os 做多、由超買區向下穿越 ob 做空，
    RSI 回到 exit_level（預設 50）出場，ATR 嚴格停損。"""
    name = "rsi_reversal"
    timeframe = "15min"
    default_params = {"n": 14, "os": 30.0, "ob": 70.0, "exit_level": 50.0, "atr_n": 14, "stop_atr": 2.0}
    param_grid = {"n": [7, 14], "os": [20.0, 25.0, 30.0], "stop_atr": [1.5, 2.5]}

    @classmethod
    def grid(cls, max_combos=None, seed=0):
        combos = super().grid(max_combos, seed)
        for c in combos:            # 超買區與超賣區對稱
            c["ob"] = 100.0 - c["os"]
        return combos

    def prepare(self, df, store=None):
        p = self.p
        r = ind.rsi(df["close"], p["n"])
        self.long_sig = ind.crossed_above(r, p["os"]).tolist()
        self.short_sig = ind.crossed_below(r, p["ob"]).tolist()
        self.r = self.arr(r)
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"sub": {"title": f"RSI({p['n']})", "levels": [p["os"], p["exit_level"], p["ob"]],
                        "lines": [{"name": "RSI", "values": self.r, "color": 3, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, a, r = self.c[i], self.atr[i], self.r[i]
        if a != a or r != r:
            return 0, NAN
        k = self.p["stop_atr"]
        if self.long_sig[i] and pos != 1:
            return 1, c - k * a
        if self.short_sig[i] and pos != -1:
            return -1, c + k * a
        if pos == 1 and r >= self.p["exit_level"]:
            return 0, NAN
        if pos == -1 and r <= self.p["exit_level"]:
            return 0, NAN
        return pos, NAN


class VWAPDeviation(Strategy):
    """10. VWAP 均價偏離（當沖）：計算每個時段的 VWAP，收盤價低於 VWAP 超過 dev_pct% 做多、
    高於超過 dev_pct% 做空，回到 VWAP 出場；停損距離 = stop_mult × 偏離門檻。
    開盤前 min_bars 根不交易（VWAP 尚不穩定），收盤前強制平倉。"""
    name = "vwap_deviation"
    timeframe = "5min"
    intraday = True
    default_params = {"dev_pct": 0.3, "stop_mult": 1.0, "min_bars": 6}
    param_grid = {"dev_pct": [0.2, 0.3, 0.5], "stop_mult": [1.0, 2.0], "min_bars": [6, 12]}

    def prepare(self, df, store=None):
        vw = ind.session_vwap(df)
        self.vwap = self.arr(vw)
        self.c = self.arr(df["close"])
        self.nbar = df.groupby("session_id").cumcount().tolist()

    def indicators(self, df):
        v = np.asarray(self.vwap, dtype=float)
        d = self.p["dev_pct"] / 100
        return {"price": [
            {"name": f"VWAP +{self.p['dev_pct']}%", "values": v * (1 + d), "color": 1, "dash": True, "seg": True},
            {"name": "VWAP", "values": v, "color": 1, "dash": False, "seg": True},
            {"name": f"VWAP -{self.p['dev_pct']}%", "values": v * (1 - d), "color": 1, "dash": True, "seg": True},
        ]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, v = self.c[i], self.vwap[i]
        if v != v:
            return 0, NAN
        dev = self.p["dev_pct"] / 100 * v
        if pos == 1:
            return (0, NAN) if c >= v else (1, NAN)
        if pos == -1:
            return (0, NAN) if c <= v else (-1, NAN)
        if self.nbar[i] + 1 < self.p["min_bars"]:
            return 0, NAN
        stop_d = self.p["stop_mult"] * dev
        if c < v - dev:
            return 1, c - stop_d
        if c > v + dev:
            return -1, c + stop_d
        return 0, NAN
