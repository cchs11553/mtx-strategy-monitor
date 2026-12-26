"""模擬交易（前進測試）：10 個策略用「事先固定的參數」持續跑真實資料，輸出監控網站要用的 JSON。

資料以每月一個 CSV.gz 存在 repo 的 data/bars/ 下（Git 友善、可長期累積），
每次執行時在暫存資料夾組成 SQLite，跑完再寫回 CSV。

流程（live_update.py 呼叫 update_and_run）：
1. data/bars/*.csv.gz + data/daily_spread.csv → 暫存 SQLite
2. 從期交所補上缺少的交易日（只保留最近 30 天，所以至少每 30 天要跑一次）
3. 把有變動的月份寫回 CSV
4. 10 個策略從資料第一天開始跑到最後一根 K 棒（不強制平倉，保留持倉狀態）
5. 輸出 docs/data/live.json
"""
from __future__ import annotations

import glob
import re
import json
import os
import urllib.error
from contextlib import closing
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .. import strategies
from ..config import BacktestConfig, CostConfig
from ..data import db as dbmod
from ..data import taifex
from ..data.continuous import adjust
from ..data.loader import DataStore
from ..engine.backtester import run_backtest
from ..engine.metrics import compute_metrics
from ..engine.sizing import MarginSizer

TPE = timezone(timedelta(hours=8))
CANDLE_LIMIT = 900          # 每個週期最多輸出幾根 K 棒到網站
BAR_COLS = ["datetime", "open", "high", "low", "close", "volume", "contract", "trading_date", "session"]

LABELS = {
    "turtle": "海龜交易法則", "ma_cross_filter": "雙均線＋大週期濾網", "orb": "ORB 開盤區間突破",
    "dual_thrust": "Dual Thrust", "bollinger_mr": "布林通道均值回歸", "macd_ema": "MACD＋EMA 共振",
    "institutional_flow": "籌碼動能（量價代理）", "adx_regime": "ADX 趨勢強度切換",
    "rsi_reversal": "RSI 超買超賣反轉", "vwap_deviation": "VWAP 均價偏離",
    "connors_rsi2": "Connors RSI(2) 回檔", "ibs_reversion": "IBS 收盤位置回歸", "gap_fade": "跳空回補（當沖）",
    "turtle_soup": "Turtle Soup 假突破", "supertrend": "SuperTrend 趨勢", "squeeze_breakout": "壓縮突破（Squeeze）",
    "intraday_momentum": "日內動能（尾盤半小時）", "double_seven": "Double 7s", "holy_grail": "Holy Grail 強趨勢回檔",
    "nr7_breakout": "NR7 窄幅突破", "overnight_drift": "隔夜效應（夜盤做多）",
}


PRODUCT_NAMES = {"MTX": "小台", "TMF": "微台", "TX": "大台"}


def _bar_prefix(product: str) -> str:
    return f"{product}_1min_"


def _spread_csv(repo: str, product: str) -> str:
    # 小台沿用舊檔名，其他商品各自一個檔
    return os.path.join(repo, "data", "daily_spread.csv" if product == "MTX" else f"daily_spread_{product}.csv")


# ------------------------------------------------------------------ CSV ⇄ SQLite
def load_repo_data(repo: str, db_path: str, product: str = "MTX") -> None:
    dbmod.init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(taifex.SPREAD_TABLE)
    files = sorted(glob.glob(os.path.join(repo, "data", "bars", _bar_prefix(product) + "*.csv.gz")))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df["contract"] = df["contract"].astype(str)
        dbmod.upsert_kline(db_path, df)
    sp = _spread_csv(repo, product)
    if os.path.exists(sp):
        s = pd.read_csv(sp, dtype={"near_contract": str, "next_contract": str})
        s = s.astype(object).where(s.notna(), None)
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.executemany("INSERT OR REPLACE INTO mtx_daily_spread VALUES (?,?,?,?,?,?)",
                             s[["trading_date", "near_contract", "next_contract", "near_price",
                                "next_price", "ticks"]].values.tolist())
    if files:
        taifex.rebuild_rollovers(db_path)
        k = dbmod.read_kline(db_path)
        dbmod.upsert_kline(db_path, adjust(k, "diff", dbmod.read_rollover(db_path)))


def save_repo_data(repo: str, db_path: str, months: set[str] | None = None, product: str = "MTX") -> None:
    os.makedirs(os.path.join(repo, "data", "bars"), exist_ok=True)
    k = dbmod.read_kline(db_path)
    k["month"] = k["trading_date"].dt.strftime("%Y-%m")
    for m, g in k.groupby("month"):
        if months is not None and m not in months:
            continue
        out = g[BAR_COLS].copy()
        out["datetime"] = out["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
        out["trading_date"] = out["trading_date"].dt.strftime("%Y-%m-%d")
        out.to_csv(os.path.join(repo, "data", "bars", f"{_bar_prefix(product)}{m}.csv.gz"), index=False)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        pd.read_sql_query("SELECT * FROM mtx_daily_spread ORDER BY trading_date", conn) \
            .to_csv(_spread_csv(repo, product), index=False)


# ------------------------------------------------------------------ 策略執行
def _clean(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _metrics_since(trades, daily_eq: pd.Series, start: pd.Timestamp, capital: float) -> dict | None:
    eq = daily_eq[daily_eq.index >= start]
    if eq.empty:
        return None
    before = daily_eq[daily_eq.index < start]
    base = float(before.iloc[-1]) if len(before) else 0.0
    tr = [t for t in trades if pd.Timestamp(t["entry_time"]) >= start]
    m = compute_metrics(tr, (eq - base).values, capital)
    return {k: _clean(v) for k, v in m.items()}


def _series_tail(values, n: int, shift=None) -> list:
    a = np.asarray(values, dtype=float)[-n:]
    if shift is not None:
        a = a - shift
    return [None if not np.isfinite(x) else round(float(x), 2) for x in a]


def _indicator_payload(strategy, df: pd.DataFrame) -> dict | None:
    """策略用到的指標，取最後 CANDLE_LIMIT 根，與 candles 對齊。
    價格區的指標從調整後價格換回原始價（與 K 線一致）。"""
    try:
        spec = strategy.indicators(df)
    except Exception as e:                      # 指標畫不出來不影響交易結果
        print(f"[ind] {strategy.name}: {e}")
        return None
    if not spec:
        return None
    off = (df["close"] - df["raw_close"]).to_numpy(dtype=float)[-CANDLE_LIMIT:]

    def line(d, shift):
        return {"name": d["name"], "color": int(d.get("color", 1)), "dash": bool(d.get("dash", False)),
                "kind": d.get("kind", "line"), "seg": bool(d.get("seg", False)), "values": _series_tail(d["values"], CANDLE_LIMIT, shift)}
    out = {"price": [line(d, off) for d in spec.get("price", [])]}
    sub = spec.get("sub")
    if sub:
        out["sub"] = {"title": sub["title"], "levels": [float(x) for x in sub.get("levels", [])],
                      "lines": [line(d, None) for d in sub["lines"]]}
    return out


def run_live(db_path: str, cfg: dict) -> dict:
    store = DataStore(db_path, include_night=cfg.get("include_night", True))
    cost = CostConfig(**cfg.get("cost", {}))
    bt = BacktestConfig(initial_capital=cfg.get("initial_capital", 10_000_000))
    fwd = pd.Timestamp(cfg["forward_start"])
    base = store.base
    daily_close = base.groupby("trading_date")["close"].last()
    out = {
        "updated_at": datetime.now(TPE).strftime("%Y-%m-%d %H:%M"),
        "data_start": str(base["trading_date"].min().date()),
        "data_end": str(base["trading_date"].max().date()),
        "last_bar": str(base["datetime"].max()),
        "last_close": float(base["close"].iloc[-1]),
        "contract": str(base["contract"].iloc[-1]),
        "n_days": int(base["trading_date"].nunique()),
        "forward_start": str(fwd.date()),
        "initial_capital": bt.initial_capital,
        "product": cfg.get("product", "MTX"),
        "product_name": PRODUCT_NAMES.get(cfg.get("product", "MTX"), cfg.get("product", "MTX")),
        "cost": cost.to_dict(),
        "include_night": cfg.get("include_night", True),
        "margin_ratio": cfg.get("sizing", {}).get("margin_ratio", 0.088),
        "min_lots": cfg.get("sizing", {}).get("min_lots", 0),
        "price": [[str(d.date()), float(c)] for d, c in daily_close.items()],
        "strategies": [],
    }
    for name, cls in strategies.REGISTRY.items():
        params = {**cls.default_params, **cfg.get("params", {}).get(name, {})}
        s = cls(params)
        sz_cfg = cfg.get("sizing", {})
        sizer = MarginSizer(alloc=sz_cfg.get("alloc", {}).get(name, 0.2), risk_pct=sz_cfg.get("risk_pct", 0.02),
                            margin_ratio=sz_cfg.get("margin_ratio", 0.088), max_lots=sz_cfg.get("max_lots", 200),
                            point_value=cost.point_value, slippage_points=cost.slippage_points,
                            min_lots=sz_cfg.get("min_lots", 0))
        frame = store.frame(s.timeframe)
        res = run_backtest(s, frame, cost_cfg=cost, bt_cfg=bt, adjust_method="diff",
                           store=store, return_equity=True, close_at_end=False, sizer=sizer)
        eq = res["daily_equity"]
        trades = res["trades"]
        last_day = float(eq.iloc[-1] - (eq.iloc[-2] if len(eq) > 1 else 0.0))
        out["strategies"].append({
            "name": name, "label": LABELS.get(name, name), "timeframe": s.timeframe,
            "intraday": bool(cls.intraday), "params": params,
            "alloc": sizer.alloc, "risk_pct": sizer.risk_pct,
            "doc": re.sub(r"^\d+\.\s*", "", " ".join((cls.__doc__ or "").split())),
            "position": res["open_position"], "pending": res["pending_order"],
            "metrics_all": {k: _clean(v) for k, v in res["metrics"].items()},
            "metrics_fwd": _metrics_since(trades, eq, fwd, bt.initial_capital),
            "equity_total": float(eq.iloc[-1]), "last_day_pnl": last_day,
            "equity": [[str(d.date()), round(float(v), 0)] for d, v in eq.items()],
            "trades": [{k: v for k, v in t.items() if k != "bars_held"} for t in trades[-40:]][::-1],
            "n_trades": len(trades),
            "ind": _indicator_payload(s, frame.df),
        })
    # K 線資料（各策略週期，原始價），網站畫買賣點用
    out["candles"] = {}
    for tf in sorted({s["timeframe"] for s in out["strategies"]}):
        f = store.frame(tf).df.tail(CANDLE_LIMIT)
        off = f["close"] - f["raw_close"]
        out["candles"][tf] = [[t.strftime("%Y-%m-%d %H:%M"), round(o, 1), round(h, 1), round(l, 1), round(c, 1), int(v)]
                              for t, o, h, l, c, v in zip(f["datetime"], f["open"] - off, f["high"] - off,
                                                          f["low"] - off, f["raw_close"], f["volume"])]
    return out


def update_and_run(repo: str, fetch: bool = True) -> dict:
    cfg_path = os.path.join(repo, "live", "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = os.path.join(tmp, "mtx.db")
        product = cfg.get("product", "MTX")
        load_repo_data(repo, db_path, product)
        new = []
        if fetch:
            try:
                new = taifex.update(db_path, adjust_method="diff", product=product)
            except (urllib.error.URLError, TimeoutError) as e:
                # 期交所擋下或連不上：用現有資料照跑，下次成功時會自動補抓（期交所保留 30 個交易日）
                print(f"::warning::期交所資料抓取失敗，改用現有資料：{e}")
        if new:
            save_repo_data(repo, db_path, {d[:7] for d in new}, product)
        result = run_live(db_path, cfg)
    result["new_days"] = new
    os.makedirs(os.path.join(repo, "docs", "data"), exist_ok=True)
    with open(os.path.join(repo, "docs", "data", "live.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    return result
