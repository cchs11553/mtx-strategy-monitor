"""市場上常見、勝率或賺賠比有公開研究的策略（2026-12 加入）。

* Connors RSI(2) 回檔：極短 RSI 超賣買進、順大趨勢，勝率高（常見 65～75%）但單筆賺得少。
* IBS 收盤位置均值回歸：收在 K 棒低檔隔根反彈，股價指數上勝率高。
* 跳空回補（當沖）：時段開盤相對前一時段收盤跳空太大時反向做回補。
* Turtle Soup 假突破：跌破 N 根新低後又收回 → 做多（反之放空），停損放在假突破的極點。
* SuperTrend 趨勢：ATR 通道翻轉跟單，勝率低但賺賠比高。
* 布林／肯特納壓縮突破（TTM Squeeze 概念）：波動收斂後放量突破，賺賠比高。

注意：外部回測的勝率、賺賠比多來自美股指數長期日線，放到台指期與較短週期不一定成立，
這裡一律用預設參數做前進測試，不做最佳化。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .base import NAN, Strategy


class ConnorsRSI2(Strategy):
    """11. Connors RSI(2) 回檔：收盤在長均線之上且 RSI(2) < os 做多；在長均線之下且 RSI(2) > 100-os 放空。
    收盤站回短均線（多）／跌破短均線（空）出場，另設 ATR 停損。"""
    name = "connors_rsi2"
    timeframe = "60min"
    default_params = {"rsi_n": 2, "os": 10.0, "trend": 200, "exit_ma": 5, "atr_n": 14, "stop_atr": 3.0}
    param_grid = {"os": [5.0, 10.0, 15.0], "trend": [100, 200], "exit_ma": [5, 10], "stop_atr": [2.0, 3.0]}

    def prepare(self, df, store=None):
        p = self.p
        self.r = self.arr(ind.rsi(df["close"], p["rsi_n"]))
        self.trend = self.arr(ind.sma(df["close"], p["trend"]))
        self.exit_ma = self.arr(ind.sma(df["close"], p["exit_ma"]))
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [{"name": f"SMA{p['trend']}（趨勢）", "values": self.trend, "color": 1, "dash": False},
                          {"name": f"SMA{p['exit_ma']}（出場）", "values": self.exit_ma, "color": 2, "dash": True}],
                "sub": {"title": f"RSI({p['rsi_n']})", "levels": [p["os"], 100 - p["os"]],
                        "lines": [{"name": "RSI2", "values": self.r, "color": 3, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, r, t, m, a = self.c[i], self.r[i], self.trend[i], self.exit_ma[i], self.atr[i]
        if r != r or t != t or m != m or a != a:
            return pos, NAN
        k, os_ = self.p["stop_atr"], self.p["os"]
        if pos == 1:
            return (0, NAN) if c > m else (1, NAN)
        if pos == -1:
            return (0, NAN) if c < m else (-1, NAN)
        if c > t and r < os_:
            return 1, c - k * a
        if c < t and r > 100 - os_:
            return -1, c + k * a
        return 0, NAN


class IBSReversion(Strategy):
    """12. IBS 收盤位置均值回歸：IBS = (收−低)/(高−低)。IBS < lo 且在趨勢均線之上做多，
    IBS > hi 且在趨勢均線之下放空；隔根 IBS 回到另一端或持有滿 max_bars 根出場，ATR 停損。"""
    name = "ibs_reversion"
    timeframe = "60min"
    default_params = {"lo": 0.15, "hi": 0.85, "trend": 100, "max_bars": 5, "atr_n": 14, "stop_atr": 2.5}
    param_grid = {"lo": [0.1, 0.2], "trend": [50, 100, 200], "max_bars": [3, 5, 10]}

    def prepare(self, df, store=None):
        p = self.p
        rng = (df["high"] - df["low"]).replace(0, np.nan)
        self.ibs = self.arr((df["close"] - df["low"]) / rng)
        self.trend = self.arr(ind.sma(df["close"], p["trend"]))
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [{"name": f"SMA{p['trend']}（趨勢）", "values": self.trend, "color": 1, "dash": False}],
                "sub": {"title": "IBS 收盤位置", "levels": [p["lo"], p["hi"]],
                        "lines": [{"name": "IBS", "values": self.ibs, "color": 3, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, b, t, a = self.c[i], self.ibs[i], self.trend[i], self.atr[i]
        if t != t or a != a:
            return pos, NAN
        p, k = self.p, self.p["stop_atr"]
        held = i - entry_i if entry_i is not None and entry_i >= 0 else 0
        if pos == 1:
            return (0, NAN) if (b == b and b > p["hi"]) or held >= p["max_bars"] else (1, NAN)
        if pos == -1:
            return (0, NAN) if (b == b and b < p["lo"]) or held >= p["max_bars"] else (-1, NAN)
        if b != b:
            return 0, NAN
        if b < p["lo"] and c > t:
            return 1, c - k * a
        if b > p["hi"] and c < t:
            return -1, c + k * a
        return 0, NAN


class GapFade(Strategy):
    """13. 跳空回補（當沖）：時段第一根開盤相對前一時段收盤跳空超過 min_gap 點（且小於 max_gap，避免消息面大缺口），
    第一根收盤後反向進場，價格回到前一時段收盤（缺口補完）出場，停損 = 缺口 × stop_mult，收盤前強制平倉。"""
    name = "gap_fade"
    timeframe = "5min"
    intraday = True
    default_params = {"min_gap": 60.0, "max_gap": 400.0, "stop_mult": 1.0, "entry_bars": 3}
    param_grid = {"min_gap": [40.0, 60.0, 100.0], "stop_mult": [0.5, 1.0, 1.5], "entry_bars": [1, 3]}

    def prepare(self, df, store=None):
        sid = df["session_id"]
        first_open = df.groupby(sid)["open"].transform("first")
        last_close = df.groupby(sid)["close"].last()
        prev_close = sid.map(last_close.shift(1))            # 前一個時段的收盤
        self.prev_close = self.arr(prev_close)
        self.gap = self.arr(first_open - prev_close)
        self.nbar = df.groupby(sid).cumcount().tolist()
        self.sid = sid.tolist()
        self.c = self.arr(df["close"])
        self._traded = -1

    def indicators(self, df):
        return {"price": [{"name": "前時段收盤（缺口目標）", "values": self.prev_close, "color": 1, "dash": True, "seg": True}]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, pc, g = self.c[i], self.prev_close[i], self.gap[i]
        if pc != pc:
            return pos, NAN
        if pos == 1:
            return (0, NAN) if c >= pc else (1, NAN)
        if pos == -1:
            return (0, NAN) if c <= pc else (-1, NAN)
        p = self.p
        if self._traded == self.sid[i] or self.nbar[i] >= p["entry_bars"]:
            return 0, NAN
        if not (p["min_gap"] <= abs(g) <= p["max_gap"]):
            return 0, NAN
        stop_d = abs(g) * p["stop_mult"]
        if g > 0 and c > pc:              # 跳空開高、尚未補 → 放空
            self._traded = self.sid[i]
            return -1, c + stop_d
        if g < 0 and c < pc:              # 跳空開低 → 做多
            self._traded = self.sid[i]
            return 1, c - stop_d
        return 0, NAN


class TurtleSoup(Strategy):
    """14. Turtle Soup 假突破（Linda Raschke）：收盤前創 N 根新低、但前一個 N 根低點至少在 gap 根之前，
    且本根收盤收回前低之上 → 做多；新高反之放空。停損放在假突破極點外 ATR×buffer，
    持有滿 max_bars 根或收盤跌回進場價下方 1 ATR 出場。"""
    name = "turtle_soup"
    timeframe = "60min"
    default_params = {"n": 20, "gap": 4, "buffer": 0.25, "max_bars": 10, "atr_n": 14}
    param_grid = {"n": [10, 20, 40], "gap": [3, 4], "max_bars": [5, 10, 20]}

    def prepare(self, df, store=None):
        p = self.p
        lo, hi = df["low"], df["high"]
        prev_lo = lo.rolling(p["n"]).min().shift(1)
        prev_hi = hi.rolling(p["n"]).max().shift(1)
        # 前 N 根最低點距今幾根（>= gap 才算「舊」低點）
        lo_age = lo.rolling(p["n"]).apply(lambda x: len(x) - 1 - np.argmin(x), raw=True).shift(1) + 1
        hi_age = hi.rolling(p["n"]).apply(lambda x: len(x) - 1 - np.argmax(x), raw=True).shift(1) + 1
        self.prev_lo, self.prev_hi = self.arr(prev_lo), self.arr(prev_hi)
        self.lo_age, self.hi_age = self.arr(lo_age), self.arr(hi_age)
        self.l, self.h, self.c = self.arr(lo), self.arr(hi), self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        n = self.p["n"]
        return {"price": [{"name": f"前 {n} 根高點", "values": self.prev_hi, "color": 2, "dash": True},
                          {"name": f"前 {n} 根低點", "values": self.prev_lo, "color": 1, "dash": True}]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, a, pl, ph = self.c[i], self.atr[i], self.prev_lo[i], self.prev_hi[i]
        if a != a or pl != pl:
            return pos, NAN
        p = self.p
        held = i - entry_i if entry_i is not None and entry_i >= 0 else 0
        if pos == 1:
            return (0, NAN) if held >= p["max_bars"] or c < entry_price - a else (1, NAN)
        if pos == -1:
            return (0, NAN) if held >= p["max_bars"] or c > entry_price + a else (-1, NAN)
        if self.l[i] < pl and c > pl and self.lo_age[i] >= p["gap"]:
            return 1, self.l[i] - p["buffer"] * a
        if self.h[i] > ph and c < ph and self.hi_age[i] >= p["gap"]:
            return -1, self.h[i] + p["buffer"] * a
        return 0, NAN


class SuperTrend(Strategy):
    """15. SuperTrend 趨勢：中價 ± mult×ATR 形成的追蹤通道，收盤突破反向通道就翻多／翻空，
    通道本身就是移動停損；被停損後要等下一次翻轉才再進場。"""
    name = "supertrend"
    timeframe = "60min"
    default_params = {"atr_n": 10, "mult": 3.0}
    param_grid = {"atr_n": [10, 14, 20], "mult": [2.0, 3.0, 4.0]}

    def prepare(self, df, store=None):
        p = self.p
        a = ind.atr(df, p["atr_n"]).to_numpy()
        hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
        c = df["close"].to_numpy()
        n = len(df)
        up_b, dn_b = hl2 - p["mult"] * a, hl2 + p["mult"] * a
        line = np.full(n, np.nan)
        dirn = np.zeros(n)
        fu, fd = np.nan, np.nan
        d = 0
        for i in range(n):
            if np.isnan(a[i]):
                continue
            fu = up_b[i] if np.isnan(fu) or c[i - 1] < fu else max(up_b[i], fu)
            fd = dn_b[i] if np.isnan(fd) or c[i - 1] > fd else min(dn_b[i], fd)
            if d == 0:
                d = 1 if c[i] > hl2[i] else -1
            elif d == 1 and c[i] < fu:
                d = -1
            elif d == -1 and c[i] > fd:
                d = 1
            dirn[i] = d
            line[i] = fu if d == 1 else fd
        self.dir = dirn.tolist()
        self.line = line.tolist()
        self._held = 0          # 目前這段趨勢中已經持有過的方向（被停損後不在同一段趨勢重複進場）

    def indicators(self, df):
        line = np.asarray(self.line)
        d = np.asarray(self.dir)
        return {"price": [{"name": "SuperTrend 多方支撐", "values": np.where(d == 1, line, np.nan), "color": 1, "dash": False},
                          {"name": "SuperTrend 空方壓力", "values": np.where(d == -1, line, np.nan), "color": 2, "dash": False}]}

    def on_bar(self, i, pos, entry_price, entry_i):
        d, ln = self.dir[i], self.line[i]
        if d == 0 or ln != ln:
            return pos, NAN
        if d != self._held:
            self._held = 0                      # 趨勢翻轉 → 解除封鎖
        if pos == 0 and self._held == d:
            return 0, NAN                       # 同一段趨勢已被停損出場，等下一次翻轉
        self._held = d
        return (1, ln) if d == 1 else (-1, ln)


class SqueezeBreakout(Strategy):
    """16. 壓縮突破（TTM Squeeze 概念）：布林通道縮進肯特納通道內代表波動收斂；
    收斂結束後的 lookback 根內，收盤突破布林上軌做多、跌破下軌放空，回到中軌出場，ATR 停損。"""
    name = "squeeze_breakout"
    timeframe = "15min"
    default_params = {"n": 20, "bb_k": 2.0, "kc_k": 1.5, "lookback": 6, "atr_n": 14, "stop_atr": 2.0}
    param_grid = {"bb_k": [1.5, 2.0], "kc_k": [1.0, 1.5, 2.0], "lookback": [3, 6, 12]}

    def prepare(self, df, store=None):
        p = self.p
        mid, up, lo = ind.bollinger(df["close"], p["n"], p["bb_k"])
        a = ind.atr(df, p["n"])
        kc_up, kc_lo = ind.ema(df["close"], p["n"]) + p["kc_k"] * a, ind.ema(df["close"], p["n"]) - p["kc_k"] * a
        squeeze = (up < kc_up) & (lo > kc_lo)
        recent = squeeze.astype(float).rolling(p["lookback"], min_periods=1).max().shift(1).fillna(0) > 0
        self.mid, self.up, self.lo = self.arr(mid), self.arr(up), self.arr(lo)
        self.kc_up, self.kc_lo = self.arr(kc_up), self.arr(kc_lo)
        self.recent = recent.tolist()
        self.sq = squeeze.astype(float).where(mid.notna())
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [{"name": f"布林上軌({p['n']},{p['bb_k']})", "values": self.up, "color": 1, "dash": False},
                          {"name": "布林中軌", "values": self.mid, "color": 1, "dash": True},
                          {"name": f"布林下軌", "values": self.lo, "color": 1, "dash": False},
                          {"name": f"肯特納上軌(×{p['kc_k']})", "values": self.kc_up, "color": 2, "dash": True},
                          {"name": "肯特納下軌", "values": self.kc_lo, "color": 2, "dash": True}],
                "sub": {"title": "壓縮中＝1", "levels": [0, 1],
                        "lines": [{"name": "壓縮", "values": self.sq, "kind": "hist"}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, m, a = self.c[i], self.mid[i], self.atr[i]
        if m != m or a != a:
            return pos, NAN
        k = self.p["stop_atr"]
        if pos == 1:
            return (0, NAN) if c < m else (1, NAN)
        if pos == -1:
            return (0, NAN) if c > m else (-1, NAN)
        if self.recent[i] and c > self.up[i]:
            return 1, c - k * a
        if self.recent[i] and c < self.lo[i]:
            return -1, c + k * a
        return 0, NAN


# ====================================================================== 國外研究／論壇策略（第二批）
class IntradayMomentum(Strategy):
    """17. 日內動能（Gao, Han, Li & Zhou 2018, Journal of Financial Economics）：
    前一日日盤收盤到今日開盤後 first_min 分鐘的報酬，預測收盤前最後半小時的方向。
    在 entry_time 那根收盤後順著該方向進場，收盤前強制平倉；|報酬| 小於 min_ret 不做。只做日盤。"""
    name = "intraday_momentum"
    timeframe = "5min"
    intraday = True
    default_params = {"first_min": 30, "entry_time": "13:10", "min_ret": 0.001}
    param_grid = {"first_min": [15, 30, 60], "entry_time": ["13:00", "13:10"], "min_ret": [0.0, 0.001, 0.003]}

    def prepare(self, df, store=None):
        p = self.p
        day = (df["session"] == "D").to_numpy()
        tod = (df["datetime"] - df["datetime"].dt.normalize())
        bar = pd.Timedelta(self.timeframe)
        # 開盤後 first_min 分鐘那一刻的價格 = 結束在 08:45+first_min 的那根收盤
        cut = pd.Timedelta(hours=8, minutes=45 + p["first_min"])
        is_cut = day & ((tod + bar) == cut).to_numpy()
        td = df["trading_date"]
        cut_px = pd.Series(np.where(is_cut, df["close"], np.nan), index=df.index).groupby(td).transform("max")
        day_close = df["close"].where(df["session"] == "D").groupby(td).last()
        prev_close = td.map(day_close.shift(1))
        self.r1 = self.arr(cut_px / prev_close - 1)
        self.r1_line = self.arr((cut_px / prev_close - 1).where(tod + bar >= cut) * 100)
        hh, mm = map(int, p["entry_time"].split(":"))
        self.entry = (day & (tod == pd.Timedelta(hours=hh, minutes=mm)).to_numpy()).tolist()

    def indicators(self, df):
        return {"sub": {"title": f"開盤前 {self.p['first_min']} 分鐘報酬（%，相對昨日日盤收盤）",
                        "levels": [-self.p["min_ret"] * 100, 0, self.p["min_ret"] * 100],
                        "lines": [{"name": "前段報酬%", "values": self.r1_line, "kind": "hist", "seg": True}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        if pos != 0 or not self.entry[i]:
            return pos, NAN
        r = self.r1[i]
        if r != r or abs(r) < self.p["min_ret"]:
            return 0, NAN
        return (1, NAN) if r > 0 else (-1, NAN)


class DoubleSeven(Strategy):
    """18. Double 7s（Larry Connors）：在長均線之上、收盤創 7 根新低 → 做多，收盤創 7 根新高出場；
    在長均線之下反向放空。ATR 停損。"""
    name = "double_seven"
    timeframe = "60min"
    default_params = {"n": 7, "trend": 200, "atr_n": 14, "stop_atr": 3.0}
    param_grid = {"n": [5, 7, 10], "trend": [100, 200], "stop_atr": [2.0, 3.0]}

    def prepare(self, df, store=None):
        p = self.p
        c = df["close"]
        self.lo = self.arr(c.rolling(p["n"]).min())
        self.hi = self.arr(c.rolling(p["n"]).max())
        self.trend = self.arr(ind.sma(c, p["trend"]))
        self.c = self.arr(c)
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        n = self.p["n"]
        return {"price": [{"name": f"SMA{self.p['trend']}（趨勢）", "values": self.trend, "color": 3, "dash": False},
                          {"name": f"{n} 根收盤新高", "values": self.hi, "color": 2, "dash": True},
                          {"name": f"{n} 根收盤新低", "values": self.lo, "color": 1, "dash": True}]}

    def on_bar(self, i, pos, entry_price, entry_i):
        c, t, a = self.c[i], self.trend[i], self.atr[i]
        if t != t or a != a or self.lo[i] != self.lo[i]:
            return pos, NAN
        k = self.p["stop_atr"]
        if pos == 1:
            return (0, NAN) if c >= self.hi[i] else (1, NAN)
        if pos == -1:
            return (0, NAN) if c <= self.lo[i] else (-1, NAN)
        if c > t and c <= self.lo[i]:
            return 1, c - k * a
        if c < t and c >= self.hi[i]:
            return -1, c + k * a
        return 0, NAN


class HolyGrail(Strategy):
    """19. Holy Grail（Linda Raschke）：ADX > adx_th 代表強趨勢，價格回檔碰到 EMA20 且收在 EMA 之上（+DI>−DI）→ 做多；
    空方反之。停損放在回檔 K 棒極點外 0.5 ATR，收盤跌破 EMA − ATR 或持有滿 max_bars 根出場。"""
    name = "holy_grail"
    timeframe = "60min"
    default_params = {"adx_n": 14, "adx_th": 30.0, "ema_n": 20, "atr_n": 14, "max_bars": 15}
    param_grid = {"adx_th": [25.0, 30.0], "ema_n": [20, 30], "max_bars": [10, 15, 30]}

    def prepare(self, df, store=None):
        p = self.p
        a, pdi, mdi = ind.adx(df, p["adx_n"])
        self.adx, self.pdi, self.mdi = self.arr(a), self.arr(pdi), self.arr(mdi)
        self.ema = self.arr(ind.ema(df["close"], p["ema_n"]))
        self.l, self.h, self.c = self.arr(df["low"]), self.arr(df["high"]), self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, p["atr_n"]))

    def indicators(self, df):
        p = self.p
        return {"price": [{"name": f"EMA{p['ema_n']}", "values": self.ema, "color": 1, "dash": False}],
                "sub": {"title": f"ADX({p['adx_n']})", "levels": [p["adx_th"]],
                        "lines": [{"name": "ADX", "values": self.adx, "color": 3, "dash": False},
                                  {"name": "+DI", "values": self.pdi, "color": 1, "dash": False},
                                  {"name": "-DI", "values": self.mdi, "color": 2, "dash": False}]}}

    def on_bar(self, i, pos, entry_price, entry_i):
        adx, e, a, c = self.adx[i], self.ema[i], self.atr[i], self.c[i]
        if adx != adx or e != e or a != a:
            return pos, NAN
        p = self.p
        held = i - entry_i if entry_i is not None and entry_i >= 0 else 0
        if pos == 1:
            return (0, NAN) if c < e - a or held >= p["max_bars"] else (1, NAN)
        if pos == -1:
            return (0, NAN) if c > e + a or held >= p["max_bars"] else (-1, NAN)
        if adx > p["adx_th"]:
            if self.pdi[i] > self.mdi[i] and self.l[i] <= e < c:
                return 1, self.l[i] - 0.5 * a
            if self.mdi[i] > self.pdi[i] and self.h[i] >= e > c:
                return -1, self.h[i] + 0.5 * a
        return 0, NAN


class NR7Breakout(Strategy):
    """20. NR7 窄幅突破（Toby Crabel）：前一根是最近 7 根中振幅最小的（波動壓縮），
    本根收盤突破它的高點做多、跌破低點放空；停損在 NR7 K 棒另一端，持有滿 max_bars 根出場。"""
    name = "nr7_breakout"
    timeframe = "60min"
    default_params = {"n": 7, "max_bars": 6, "window": 3}
    param_grid = {"n": [4, 7], "max_bars": [3, 6, 12], "window": [1, 3]}

    def prepare(self, df, store=None):
        p = self.p
        rng = df["high"] - df["low"]
        is_nr = rng <= rng.rolling(p["n"]).min()
        # 最近一根 NR K 棒的高低點，有效 window 根
        nr_hi = df["high"].where(is_nr).ffill()
        nr_lo = df["low"].where(is_nr).ffill()
        age = (~is_nr).astype(int).groupby(is_nr.cumsum()).cumsum()
        valid = (age >= 1) & (age <= p["window"])
        self.nr_hi = self.arr(nr_hi.shift(0).where(valid))
        self.nr_lo = self.arr(nr_lo.shift(0).where(valid))
        self.c = self.arr(df["close"])

    def indicators(self, df):
        return {"price": [{"name": "NR7 高點", "values": self.nr_hi, "color": 2, "dash": False},
                          {"name": "NR7 低點", "values": self.nr_lo, "color": 1, "dash": False}]}

    def on_bar(self, i, pos, entry_price, entry_i):
        held = i - entry_i if entry_i is not None and entry_i >= 0 else 0
        if pos != 0:
            return (0, NAN) if held >= self.p["max_bars"] else (pos, NAN)
        hi, lo, c = self.nr_hi[i], self.nr_lo[i], self.c[i]
        if hi != hi:
            return 0, NAN
        if c > hi:
            return 1, lo
        if c < lo:
            return -1, hi
        return 0, NAN


class OvernightDrift(Strategy):
    """21. 隔夜效應（Overnight drift，多篇研究指出股價指數報酬多半發生在收盤到隔天開盤之間）：
    日盤最後一根收盤後做多、持有整個夜盤，到隔天日盤開盤出場。只做多，ATR 停損。"""
    name = "overnight_drift"
    timeframe = "60min"
    default_params = {"atr_n": 14, "stop_atr": 3.0}
    param_grid = {"stop_atr": [2.0, 3.0, 5.0]}

    def prepare(self, df, store=None):
        last = df["session_last"].to_numpy(dtype=bool)
        day = (df["session"] == "D").to_numpy()
        self.enter = (last & day).tolist()
        self.exit = (last & ~day).tolist()
        self.c = self.arr(df["close"])
        self.atr = self.arr(ind.atr(df, self.p["atr_n"]))

    def on_bar(self, i, pos, entry_price, entry_i):
        a = self.atr[i]
        if pos == 1:
            return (0, NAN) if self.exit[i] else (1, NAN)
        if self.enter[i] and a == a:
            return 1, self.c[i] - self.p["stop_atr"] * a
        return 0, NAN
