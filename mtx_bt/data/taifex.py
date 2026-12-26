"""期交所（TAIFEX）免費逐筆成交資料 → 小台近月 1 分 K。

來源：https://www.taifex.com.tw/cht/3/dlFutPrevious30DaysSalesData
期交所只保留「最近 30 個交易日」的逐筆成交檔（每日 zip，Big5 編碼 CSV），
所以必須每天抓、自己累積。每個交易日的檔案包含前一晚的夜盤（15:00–05:00）與當天日盤。

處理規則：
* 只取商品代號 MTX、月合約（排除週選 W、排除價差單 a/b）。
* 近月 = 當天檔案中到期月份最小的月合約（結算日當天仍是即將到期的合約）。
* 成交數量欄位是買+賣（B+S），除以 2 才是口數。
* 13:45、05:00 收盤集合競價的成交歸到前一分鐘（13:44、04:59）的 K 棒。
* 同時記錄「次近月」在近月最後一筆成交時的價格，換月時用來計算精確的換月價差（寫入 mtx_rollover）。
* 原始逐筆資料（只留 MTX）另存成 csv.gz 歸檔，期交所刪除後仍可重建其他週期。
"""
from __future__ import annotations

import io
import os
import re
from contextlib import closing
import sqlite3
import time
import urllib.request
import zipfile

import pandas as pd

from . import db as dbmod
from .continuous import adjust
from .loader import assign_sessions

PAGE = "https://www.taifex.com.tw/cht/3/dlFutPrevious30DaysSalesData"
ZIP_URL = "https://www.taifex.com.tw/file/taifex/Dailydownload/DailydownloadCSV/Daily_{d}.zip"
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.taifex.com.tw/cht/3/dlFutPrevious30DaysSalesData",
}

SPREAD_TABLE = """
CREATE TABLE IF NOT EXISTS mtx_daily_spread (
    trading_date  TEXT PRIMARY KEY,
    near_contract TEXT, next_contract TEXT,
    near_price    REAL, next_price REAL,   -- 近月最後一筆成交時，兩個合約的最新成交價
    ticks         INTEGER                  -- 近月逐筆筆數（檢查資料是否完整）
);
"""


def _get(url: str, retries: int = 3, timeout: int = 120) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


def available_dates() -> list[str]:
    """回傳期交所目前提供下載的交易日（'YYYY_MM_DD'），由舊到新。"""
    html = _get(PAGE).decode("utf-8", "ignore")
    return sorted(set(re.findall(r"DailydownloadCSV/Daily_(\d{4}_\d{2}_\d{2})\.zip", html)))


def read_ticks(zip_bytes: bytes, product: str = "MTX") -> pd.DataFrame:
    """解壓並只保留指定商品（MTX 小台、TMF 微台、TX 大台）月合約（非價差）的逐筆成交。"""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        raw = z.read(name)
    lines = raw.split(b"\n")
    keep = [l for l in lines[1:] if b"," + product.encode() + b" " in l[:20] or b"," + product.encode() + b"," in l[:20]]
    df = pd.read_csv(io.BytesIO(b"\n".join(keep)), header=None, dtype=str,
                     names=["date", "product", "contract", "time", "price", "qty", "near", "far", "auction"])
    for c in ["product", "contract", "time"]:
        df[c] = df[c].str.strip()
    df = df[(df["product"] == product) & df["contract"].str.fullmatch(r"\d{6}")].copy()
    df["datetime"] = pd.to_datetime(df["date"].str.strip() + df["time"].str.zfill(6), format="%Y%m%d%H%M%S")
    df["price"] = df["price"].astype(float)
    df["qty"] = df["qty"].astype(float) / 2          # B+S → 口數
    return df[["datetime", "contract", "price", "qty"]].sort_values("datetime", kind="stable").reset_index(drop=True)


def ticks_to_bars(ticks: pd.DataFrame, trading_date: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """近月逐筆 → 1 分 K，並回傳當天近月 / 次近月價差資訊。"""
    months = sorted(ticks["contract"].unique())
    near = months[0]
    t = ticks[ticks["contract"] == near]
    minute = t["datetime"].dt.floor("min")
    tod = minute - minute.dt.normalize()
    # 收盤集合競價（13:45、05:00）併入前一分鐘
    close_call = (tod == pd.Timedelta(hours=13, minutes=45)) | (tod == pd.Timedelta(hours=5))
    minute = minute.where(~close_call, minute - pd.Timedelta(minutes=1))
    g = t.groupby(minute.values)
    bars = pd.DataFrame({"open": g["price"].first(), "high": g["price"].max(), "low": g["price"].min(),
                         "close": g["price"].last(), "volume": g["qty"].sum()})
    bars.index.name = "datetime"
    bars = bars.reset_index()
    bars["contract"] = near
    info = {"trading_date": trading_date.strftime("%Y-%m-%d"), "near_contract": near,
            "next_contract": None, "near_price": float(t["price"].iloc[-1]), "next_price": None,
            "ticks": int(len(t))}
    if len(months) > 1:
        nxt = ticks[(ticks["contract"] == months[1]) & (ticks["datetime"] <= t["datetime"].iloc[-1])]
        if len(nxt):
            info.update(next_contract=months[1], next_price=float(nxt["price"].iloc[-1]))
    return bars, info


def stored_dates(db_path: str) -> set[str]:
    dbmod.init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(SPREAD_TABLE)
        return {r[0] for r in conn.execute("SELECT trading_date FROM mtx_daily_spread")}


def rebuild_rollovers(db_path: str) -> int:
    """依 mtx_daily_spread 找出換月點，寫入精確換月價差。"""
    with closing(sqlite3.connect(db_path)) as conn, conn:
        sp = pd.read_sql_query("SELECT * FROM mtx_daily_spread ORDER BY trading_date", conn)
        first_bar = dict(conn.execute("SELECT trading_date, MIN(datetime) FROM mtx_kline GROUP BY trading_date"))
    rows = []
    for prev, cur in zip(sp.itertuples(), sp.iloc[1:].itertuples()):
        if cur.near_contract != prev.near_contract:
            if prev.next_contract == cur.near_contract and prev.next_price is not None:
                gap = prev.next_price - prev.near_price
            else:
                gap = None  # 沒有重疊報價 → 交給 continuous.adjust 用跳空估計
            if gap is not None and cur.trading_date in first_bar:
                rows.append({"roll_datetime": first_bar[cur.trading_date], "old_contract": prev.near_contract,
                             "new_contract": cur.near_contract, "price_gap": gap,
                             "ratio": prev.next_price / prev.near_price})
    if rows:
        dbmod.write_rollover(db_path, pd.DataFrame(rows))
    return len(rows)


def update(db_path: str, archive_dir: str | None = None, adjust_method: str = "diff",
           verbose: bool = True, product: str = "MTX") -> list[str]:
    """下載期交所提供、但資料庫還沒有的交易日，轉成 1 分 K 寫入。回傳新增的交易日。"""
    have = stored_dates(db_path)
    new = []
    for d in available_dates():
        td = pd.Timestamp(d.replace("_", "-"))
        if td.strftime("%Y-%m-%d") in have:
            continue
        ticks = read_ticks(_get(ZIP_URL.format(d=d)), product)
        if ticks.empty:
            if verbose:
                print(f"{d}: 沒有 {product} 成交，略過")
            continue
        if archive_dir:
            os.makedirs(archive_dir, exist_ok=True)
            ticks.to_csv(os.path.join(archive_dir, f"{product}_ticks_{d}.csv.gz"), index=False)
        bars, info = ticks_to_bars(ticks, td)
        bars = assign_sessions(bars)
        bars["trading_date"] = td                 # 以檔案日期為準（夜盤已含在當日檔）
        dbmod.upsert_kline(db_path, bars)
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO mtx_daily_spread VALUES (:trading_date,:near_contract,"
                         ":next_contract,:near_price,:next_price,:ticks)", info)
        new.append(td.strftime("%Y-%m-%d"))
        if verbose:
            n_day = int((bars["session"] == "D").sum())
            print(f"{d}: {info['near_contract']} 日盤 {n_day} 根、夜盤 {len(bars) - n_day} 根，"
                  f"收 {info['near_price']:.0f}")
    if new:
        rebuild_rollovers(db_path)
        df = dbmod.read_kline(db_path)
        dbmod.upsert_kline(db_path, adjust(df, adjust_method, dbmod.read_rollover(db_path)))
    return new
