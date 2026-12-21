"""7. 三大法人籌碼動能策略。

資料來源（params['source']）：
* 'real'  ：使用 mtx_institutional 的外資台指期未平倉淨口數（可加外資現貨買賣超）。
            法人資料在交易日 15:00 後才公佈，所以第 t 日收盤時只能用到 t-1 日的資料。
* 'proxy' ：沒有籌碼資料時，用「量價動能」代理：
            Σ((close-open)×volume) / Σ(volume)，再除以 ATR 標準化。
* 'auto'  ：資料表有資料就用 real，否則 proxy。

訊號：特徵做 z-score（滾動 z_win 日），z > z_th 做多、z < -z_th 放空，
|z| 回落到 z_exit 以內出場，另設 ATR 停損。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .base import NAN, Strategy


class InstitutionalFlow(Strategy):
    name = "institutional_flow"
    timeframe = "D"
    default_params = {"source": "auto", "lookback": 5, "z_win": 60, "z_th": 1.0, "z_exit": 0.0,
                      "spot_weight": 0.0, "atr_n": 20, "stop_atr": 3.0}
    param_grid = {"lookback": [3, 5, 10], "z_th": [0.5, 1.0], "stop_atr": [2.0, 3.0]}

    def _feature(self, df: pd.DataFrame, store) -> pd.Series:
        p = self.p
        inst = store.institutional() if store is not None else pd.DataFrame()
        use_real = p["source"] == "real" or (p["source"] == "auto" and len(inst) > 0)
        if use_real:
            if len(inst) == 0:
                raise RuntimeError("source='real' 但 mtx_institutional 沒有資料")
            s = inst.set_index("trade_date")
            feat = s["foreign_fut_oi_net"].diff(p["lookback"])
            if p["spot_weight"]:
                spot = s["foreign_spot_net"].rolling(p["lookback"]).sum()
                feat = _z(feat, p["z_win"]) + p["spot_weight"] * _z(spot, p["z_win"])
            else:
                feat = _z(feat, p["z_win"])
            # 落後一日：第 t 日 K 棒只能看到 t-1 日（含）以前公佈的籌碼
            feat = feat.shift(1)
            self.source_used = "real"
            return pd.Series(df["trading_date"].map(feat).to_numpy(dtype=float), index=df.index)
        mom = ((df["close"] - df["open"]) * df["volume"]).rolling(p["lookback"]).sum() \
            / df["volume"].rolling(p["lookback"]).sum()
        a = ind.atr(df, p["atr_n"])
        self.source_used = "proxy"
        return _z(mom / a, p["z_win"])

    def prepare(self, df, store=None):
        self.z = self.arr(self._feature(df, store))
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, self.p["atr_n"]))

    def indicators(self, df):
        p = self.p
        src = "籌碼" if getattr(self, "source_used", "proxy") == "real" else "量價動能"
        return {"sub": {"title": f"{src} z-score（{p['z_win']}日）", "levels": [-p["z_th"], 0, p["z_th"]],
                        "lines": [{"name": "z", "values": self.z, "color": 3, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        z, c, a = self.z[i], self.c[i], self.atr[i]
        if z != z or a != a:
            return 0, NAN
        p, k = self.p, self.p["stop_atr"]
        if z > p["z_th"] and pos != 1:
            return 1, c - k * a
        if z < -p["z_th"] and pos != -1:
            return -1, c + k * a
        if pos == 1 and z <= p["z_exit"]:
            return 0, NAN
        if pos == -1 and z >= -p["z_exit"]:
            return 0, NAN
        return pos, NAN


def _z(s: pd.Series, win: int) -> pd.Series:
    m = s.rolling(win, min_periods=win).mean()
    sd = s.rolling(win, min_periods=win).std()
    return (s - m) / sd.replace(0, np.nan)
