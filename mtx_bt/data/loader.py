"""資料載入層：CSV 匯入、日夜盤 / 交易日歸屬、K 棒重採樣、樣本內外切分。

K 棒時間標記慣例：以「起始時間」標記（08:45 那根代表 08:45:00–08:45:59）。
若你的 CSV 是以結束時間標記，匯入時請設定 label='end'，系統會自動往前平移一個週期。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import db as dbmod
from .continuous import adjust

DAY_START = pd.Timedelta(hours=8, minutes=45)
DAY_END = pd.Timedelta(hours=13, minutes=45)
NIGHT_START = pd.Timedelta(hours=15)
NIGHT_END = pd.Timedelta(hours=5)


# --------------------------------------------------------------------------- 交易時段
def assign_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """加上 session ('D'/'N') 與 trading_date。夜盤歸屬到「下一個交易日」。

    例如週五 15:00 開始的夜盤（含週六凌晨）屬於下週一的交易日。
    不在日盤或夜盤時段內的 K 棒會被丟棄。
    """
    df = df.sort_values("datetime").reset_index(drop=True).copy()
    t = df["datetime"] - df["datetime"].dt.normalize()
    is_day = (t >= DAY_START) & (t < DAY_END)
    is_night = (t >= NIGHT_START) | (t < NIGHT_END)
    df = df[is_day | is_night].copy()
    t = t[df.index]
    df["session"] = np.where(is_day[df.index], "D", "N")

    cal = df["datetime"].dt.normalize()
    day_dates = np.sort(cal[df["session"] == "D"].unique())
    td = cal.copy()
    night = df["session"] == "N"
    if night.any():
        # 夜盤開始的日曆日：15:00 之後為當天，凌晨 00:00–05:00 屬於前一天開始的夜盤
        start_date = cal[night] - pd.to_timedelta((t[night] < NIGHT_END).astype(int), unit="D")
        if len(day_dates):
            pos = np.searchsorted(day_dates, start_date.values, side="right")
            nxt = np.where(pos < len(day_dates), day_dates[np.minimum(pos, len(day_dates) - 1)],
                           np.datetime64("NaT", "ns"))
            nxt = pd.to_datetime(nxt)
        else:
            nxt = pd.Series(pd.NaT, index=start_date.index)
        fallback = start_date + pd.offsets.BDay(1)
        td[night] = np.where(pd.isna(nxt), fallback.values, np.asarray(nxt, dtype="datetime64[ns]"))
    df["trading_date"] = pd.to_datetime(td)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- 匯入
def import_csv(path: str, db_path: str, adjust_method: str = "diff", label: str = "start",
               bar_minutes: int = 1, column_map: dict | None = None,
               datetime_format: str | None = None) -> int:
    """匯入 CSV 到 mtx_kline。

    CSV 至少需要 datetime, open, high, low, close, volume 欄位；contract 欄位建議提供
    （沒有的話視為單一合約，不做換月還原）。欄名不同時用 column_map 對應，例如
    {'Date Time': 'datetime', 'Vol': 'volume'}。
    """
    raw = pd.read_csv(path)
    if column_map:
        raw = raw.rename(columns=column_map)
    raw.columns = [c.strip().lower() for c in raw.columns]
    need = {"datetime", "open", "high", "low", "close", "volume"}
    miss = need - set(raw.columns)
    if miss:
        raise ValueError(f"CSV 缺少欄位: {miss}")
    raw["datetime"] = pd.to_datetime(raw["datetime"], format=datetime_format)
    if label == "end":
        raw["datetime"] -= pd.Timedelta(minutes=bar_minutes)
    if "contract" not in raw:
        raw["contract"] = "CONT"
    raw["contract"] = raw["contract"].astype(str)
    raw = raw.drop_duplicates("datetime", keep="last")
    df = assign_sessions(raw)
    dbmod.init_db(db_path)
    rolls = dbmod.read_rollover(db_path)
    df = adjust(df, adjust_method, rolls)
    return dbmod.upsert_kline(db_path, df)


def rebuild_adjusted(db_path: str, method: str = "diff") -> None:
    """改變還原方式（或補上 mtx_rollover 後）重新計算 adj_* 欄位。"""
    df = dbmod.read_kline(db_path)
    df = adjust(df, method, dbmod.read_rollover(db_path))
    dbmod.upsert_kline(db_path, df)


# --------------------------------------------------------------------------- 重採樣
def _session_start(df: pd.DataFrame) -> pd.Series:
    cal = df["datetime"].dt.normalize()
    t = df["datetime"] - cal
    day = df["session"] == "D"
    night_start_date = cal - pd.to_timedelta((t < NIGHT_END).astype(int), unit="D")
    return pd.Series(np.where(day, cal + DAY_START, night_start_date + NIGHT_START), index=df.index)


def resample(base: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """把 1 分 K 重採樣成 '5min'/'15min'/'60min'... 或 'D'（依交易日彙總）。

    分鐘週期以每個時段的開盤時間為錨點切割，不會把日盤與夜盤混在同一根 K 棒裡。
    """
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
           "adj_open": "first", "adj_high": "max", "adj_low": "min", "adj_close": "last",
           "contract": "last", "trading_date": "first", "session": "first", "datetime": "first"}
    if timeframe.upper() in {"D", "1D"}:
        out = base.groupby("trading_date", sort=True).agg(agg).reset_index(drop=True)
        out["session"] = "ALL"
    else:
        tf = pd.Timedelta(timeframe)
        start = _session_start(base)
        key = start + ((base["datetime"] - start) // tf) * tf
        out = base.groupby(key.values, sort=True).agg(agg)
        out["datetime"] = out.index
        out = out.reset_index(drop=True)
    return out


@dataclass
class Frame:
    """引擎與策略共用的資料結構。open/high/low/close 為還原價，raw_* 為原始價。"""
    df: pd.DataFrame
    timeframe: str


def to_frame(bars: pd.DataFrame, timeframe: str) -> Frame:
    df = pd.DataFrame({
        "datetime": bars["datetime"].values,
        "open": bars["adj_open"].values, "high": bars["adj_high"].values,
        "low": bars["adj_low"].values, "close": bars["adj_close"].values,
        "volume": bars["volume"].values.astype(float),
        "raw_open": bars["open"].values, "raw_close": bars["close"].values,
        "contract": bars["contract"].values,
        "trading_date": pd.to_datetime(bars["trading_date"]).values,
        "session": bars["session"].values,
    })
    if timeframe.upper() in {"D", "1D"}:
        df["session_id"] = np.arange(len(df))
    else:
        df["session_id"] = df.groupby(["trading_date", "session"], sort=False).ngroup().to_numpy()
    sid = df["session_id"].values
    df["session_last"] = np.r_[sid[1:] != sid[:-1], True]
    df["session_first"] = np.r_[True, sid[1:] != sid[:-1]]
    return Frame(df=df, timeframe=timeframe)


class DataStore:
    """每個進程各自持有一份：從 SQLite 讀一次 1 分 K，依需要快取各週期 Frame。"""

    def __init__(self, db_path: str, include_night: bool = False):
        base = dbmod.read_kline(db_path)
        if base.empty:
            raise RuntimeError("mtx_kline 是空的，請先匯入 CSV 或執行模擬資料產生器。")
        if base["adj_close"].isna().any():
            for c in ["open", "high", "low", "close"]:
                base[f"adj_{c}"] = base[f"adj_{c}"].fillna(base[c])
        if not include_night:
            base = base[base["session"] == "D"].reset_index(drop=True)
        self.base = base
        self.db_path = db_path
        self._cache: dict[str, Frame] = {}
        self._inst: pd.DataFrame | None = None

    def frame(self, timeframe: str) -> Frame:
        if timeframe not in self._cache:
            bars = self.base if timeframe in {"1min", "1T"} else resample(self.base, timeframe)
            self._cache[timeframe] = to_frame(bars, timeframe)
        return self._cache[timeframe]

    def institutional(self) -> pd.DataFrame:
        if self._inst is None:
            try:
                self._inst = dbmod.read_institutional(self.db_path)
            except Exception:
                self._inst = pd.DataFrame()
        return self._inst

    def split_dates(self, in_sample_ratio: float) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        """依交易日切分：回傳 {label: (start_trading_date, end_trading_date_exclusive)}。"""
        dates = np.sort(self.base["trading_date"].unique())
        cut = int(len(dates) * in_sample_ratio)
        first, cutoff = pd.Timestamp(dates[0]), pd.Timestamp(dates[cut])
        end = pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)
        return {"is": (first, cutoff), "oos": (cutoff, end)}
