"""SQLite 資料庫層：建表、K 線讀寫、回測結果寫入。

設計原則：
* 只有「主進程」會寫入資料庫；子進程只做計算並回傳結果，避免 SQLite 寫鎖衝突。
* mtx_kline 同時保存原始價（open/high/low/close）與還原價（adj_*），
  訊號用還原價計算，期交稅用原始價計算。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Iterable

import pandas as pd

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS mtx_kline (
    datetime      TEXT PRIMARY KEY,      -- K 棒起始時間 'YYYY-MM-DD HH:MM:SS'
    open          REAL NOT NULL,
    high          REAL NOT NULL,
    low           REAL NOT NULL,
    close         REAL NOT NULL,
    volume        REAL NOT NULL,
    contract      TEXT NOT NULL,         -- 該根 K 棒所屬合約，例如 '202401'
    trading_date  TEXT,                  -- 交易日（夜盤歸屬到下一個交易日）
    session       TEXT,                  -- 'D' 日盤 / 'N' 夜盤
    adj_open      REAL,
    adj_high      REAL,
    adj_low       REAL,
    adj_close     REAL
);
CREATE INDEX IF NOT EXISTS idx_kline_tdate ON mtx_kline(trading_date);

-- 換月跳空表（選填）。若有精確的新舊合約價差就填這裡，否則系統用換月當下的跳空估計。
CREATE TABLE IF NOT EXISTS mtx_rollover (
    roll_datetime TEXT PRIMARY KEY,      -- 新合約第一根 K 棒時間
    old_contract  TEXT NOT NULL,
    new_contract  TEXT NOT NULL,
    price_gap     REAL NOT NULL,         -- 新合約價 - 舊合約價（同一時點）
    ratio         REAL                   -- 新合約價 / 舊合約價（比例還原用）
);

-- 三大法人籌碼接口（選填）。資料於交易日 15:00 後公佈，策略端一律落後一日使用。
CREATE TABLE IF NOT EXISTS mtx_institutional (
    trade_date          TEXT PRIMARY KEY,
    foreign_fut_oi_net  REAL,            -- 外資台指期未平倉淨口數
    foreign_spot_net    REAL,            -- 外資現貨買賣超（億元）
    trust_spot_net      REAL,            -- 投信現貨買賣超（選填）
    dealer_spot_net     REAL             -- 自營商現貨買賣超（選填）
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id       TEXT NOT NULL,        -- 同一次實驗的批次編號
    strategy_name  TEXT NOT NULL,
    data_split     TEXT NOT NULL,        -- in_sample_70 / out_sample_30
    params_json    TEXT NOT NULL,
    win_rate       REAL,                 -- %
    profit_factor  REAL,                 -- 毛利 / 毛損（無虧損交易時為 NULL）
    mdd            REAL,                 -- 最大回撤 %（以初始資金 + 累積損益為權益）
    mdd_amount     REAL,                 -- 最大回撤金額（元）
    sharpe_ratio   REAL,                 -- 日報酬年化
    total_trades   INTEGER,
    net_profit     REAL,                 -- 淨損益（元，已扣手續費、期交稅、滑價）
    total_cost     REAL,                 -- 手續費 + 期交稅（元，滑價已含在成交價）
    avg_trade      REAL,
    timeframe      TEXT,
    period_start   TEXT,
    period_end     TEXT,
    is_selected    INTEGER DEFAULT 0,    -- 1 = 樣本內被選中、並拿去跑樣本外的參數組
    cost_json      TEXT,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_batch ON backtest_runs(batch_id, strategy_name, data_split);

CREATE TABLE IF NOT EXISTS trade_logs (
    trade_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES backtest_runs(run_id) ON DELETE CASCADE,
    entry_time   TEXT NOT NULL,
    exit_time    TEXT NOT NULL,
    direction    INTEGER NOT NULL,       -- 1 多 / -1 空
    entry_price  REAL NOT NULL,          -- 原始價（含滑價）
    exit_price   REAL NOT NULL,          -- 原始價（含滑價）
    pnl          REAL NOT NULL,          -- 淨損益（元）
    fee_tax      REAL NOT NULL,          -- 手續費 + 期交稅（含換月轉倉成本）
    exit_reason  TEXT,                   -- signal / stop / session_end / window_end
    qty          INTEGER DEFAULT 1       -- 口數
);
CREATE INDEX IF NOT EXISTS idx_trades_run ON trade_logs(run_id);
"""


@contextmanager
def connect(db_path: str):
    conn = sqlite3.connect(db_path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------------- K 線
KLINE_COLS = ["datetime", "open", "high", "low", "close", "volume", "contract",
              "trading_date", "session", "adj_open", "adj_high", "adj_low", "adj_close"]


def upsert_kline(db_path: str, df: pd.DataFrame, chunk: int = 50_000) -> int:
    """寫入 K 線（datetime 重複時覆蓋）。df 需含 KLINE_COLS 中的欄位，缺少的補 NULL。"""
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    if "trading_date" in out and out["trading_date"].notna().any():
        out["trading_date"] = pd.to_datetime(out["trading_date"]).dt.strftime("%Y-%m-%d")
    for c in KLINE_COLS:
        if c not in out:
            out[c] = None
    rows = out[KLINE_COLS].astype(object).where(out[KLINE_COLS].notna(), None).values.tolist()
    sql = f"INSERT OR REPLACE INTO mtx_kline ({','.join(KLINE_COLS)}) VALUES ({','.join('?' * len(KLINE_COLS))})"
    with connect(db_path) as conn:
        for i in range(0, len(rows), chunk):
            conn.executemany(sql, rows[i:i + chunk])
    return len(rows)


def read_kline(db_path: str) -> pd.DataFrame:
    with connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM mtx_kline ORDER BY datetime", conn)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    return df


def read_rollover(db_path: str) -> pd.DataFrame:
    with connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM mtx_rollover ORDER BY roll_datetime", conn)
    df["roll_datetime"] = pd.to_datetime(df["roll_datetime"])
    return df


def write_rollover(db_path: str, df: pd.DataFrame) -> None:
    out = df.copy()
    out["roll_datetime"] = pd.to_datetime(out["roll_datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    if "ratio" not in out:
        out["ratio"] = None
    with connect(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO mtx_rollover VALUES (?,?,?,?,?)",
            out[["roll_datetime", "old_contract", "new_contract", "price_gap", "ratio"]].values.tolist(),
        )


def read_institutional(db_path: str) -> pd.DataFrame:
    with connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM mtx_institutional ORDER BY trade_date", conn)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def write_institutional(db_path: str, df: pd.DataFrame) -> None:
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")
    cols = ["trade_date", "foreign_fut_oi_net", "foreign_spot_net", "trust_spot_net", "dealer_spot_net"]
    for c in cols:
        if c not in out:
            out[c] = None
    with connect(db_path) as conn:
        conn.executemany(f"INSERT OR REPLACE INTO mtx_institutional ({','.join(cols)}) VALUES (?,?,?,?,?)",
                         out[cols].astype(object).where(out[cols].notna(), None).values.tolist())


# --------------------------------------------------------------------------- 回測結果
def write_run(conn: sqlite3.Connection, batch_id: str, result: dict, cost: dict,
              save_trades: bool = True) -> int:
    m = result["metrics"]
    cur = conn.execute(
        """INSERT INTO backtest_runs (batch_id, strategy_name, data_split, params_json, win_rate,
               profit_factor, mdd, mdd_amount, sharpe_ratio, total_trades, net_profit, total_cost,
               avg_trade, timeframe, period_start, period_end, is_selected, cost_json, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (batch_id, result["strategy_name"], result["data_split"],
         json.dumps(result["params"], ensure_ascii=False, sort_keys=True),
         m["win_rate"], m["profit_factor"], m["mdd"], m["mdd_amount"], m["sharpe_ratio"],
         m["total_trades"], m["net_profit"], m["total_cost"], m["avg_trade"],
         result.get("timeframe"), result.get("period_start"), result.get("period_end"),
         int(result.get("is_selected", 0)), json.dumps(cost),
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    run_id = cur.lastrowid
    if save_trades and result.get("trades"):
        conn.executemany(
            """INSERT INTO trade_logs (run_id, entry_time, exit_time, direction, entry_price,
                   exit_price, pnl, fee_tax, exit_reason, qty) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            [(run_id, t["entry_time"], t["exit_time"], t["direction"], t["entry_price"],
              t["exit_price"], t["pnl"], t["fee_tax"], t["exit_reason"], t.get("qty", 1))
             for t in result["trades"]],
        )
    return run_id


def write_runs(db_path: str, batch_id: str, results: Iterable[dict], cost: dict,
               save_trades_fn=lambda r: True) -> list[int]:
    ids = []
    with connect(db_path) as conn:
        for r in results:
            ids.append(write_run(conn, batch_id, r, cost, save_trades_fn(r)))
    return ids
