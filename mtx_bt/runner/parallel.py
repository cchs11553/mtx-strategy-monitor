"""多策略並行回測：樣本內格點搜尋 → 選參 → 樣本外驗證 → 寫入 SQLite。

流程
1. 依交易日把資料切成前 70%（樣本內）與後 30%（樣本外）。
2. 所有策略的所有參數組在樣本內並行回測（ProcessPoolExecutor）。
3. 每個策略依樣本內 select_metric（預設 Sharpe）選出最佳參數組，
   且交易次數需 >= min_trades_is，避免挑到只交易幾次、靠運氣的組合。
4. 用「同一組參數」在樣本外回測（指標可借用樣本內資料暖機，但只計樣本外交易）。
5. 主進程統一寫入 backtest_runs / trade_logs。子進程不碰資料庫寫入，避免 SQLite 鎖。
"""
from __future__ import annotations

import os
from contextlib import closing
import sqlite3
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import pandas as pd

from .. import strategies
from ..config import BacktestConfig, CostConfig, DataConfig, RunConfig, SplitConfig
from ..data import db as dbmod
from ..data.loader import DataStore
from ..engine.backtester import run_backtest

# ---------------------------------------------------------------- 子進程
_STORE: DataStore | None = None
_CFG: dict = {}


def _init_worker(data_cfg: DataConfig, cost_cfg: CostConfig, bt_cfg: BacktestConfig) -> None:
    global _STORE, _CFG
    _STORE = DataStore(data_cfg.db_path, data_cfg.include_night)
    _CFG = {"cost": cost_cfg, "bt": bt_cfg, "adjust": data_cfg.adjust_method}


def _run_task(task: dict) -> dict:
    t0 = time.perf_counter()
    try:
        cls = strategies.get(task["strategy"])
        strat = cls(task["params"])
        frame = _STORE.frame(strat.timeframe)
        res = run_backtest(strat, frame, task["start"], task["end"], _CFG["cost"], _CFG["bt"],
                           _CFG["adjust"], store=_STORE)
        res.update({"strategy_name": task["strategy"], "params": task["params"],
                    "data_split": task["split"], "timeframe": strat.timeframe,
                    "elapsed": time.perf_counter() - t0, "error": None})
        if hasattr(strat, "source_used"):
            res["params"] = {**task["params"], "source_used": strat.source_used}
        return res
    except Exception as e:  # 單一參數組失敗不影響其他
        return {"strategy_name": task["strategy"], "params": task["params"], "data_split": task["split"],
                "error": f"{e}\n{traceback.format_exc()}", "trades": [], "metrics": None}


# ---------------------------------------------------------------- 主進程
def split_dates(db_path: str, ratio: float, include_night: bool) -> dict:
    q = "SELECT DISTINCT trading_date FROM mtx_kline" + ("" if include_night else " WHERE session='D'") \
        + " ORDER BY trading_date"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        dates = pd.to_datetime(pd.read_sql_query(q, conn)["trading_date"])
    if len(dates) < 10:
        raise RuntimeError(f"交易日只有 {len(dates)} 天，資料太短，至少需要 10 天")
    if len(dates) < 250:
        print(f"  [注意] 只有 {len(dates)} 個交易日（不到一年），結果僅供觀察流程與策略行為，"
              "不足以判斷參數是否可靠；日線策略（海龜、法人籌碼）可能完全沒有訊號。")
    cut = int(len(dates) * ratio)
    return {"is": (dates.iloc[0], dates.iloc[cut]),
            "oos": (dates.iloc[cut], dates.iloc[-1] + pd.Timedelta(days=1)),
            "is_last": dates.iloc[cut - 1], "oos_last": dates.iloc[-1],
            "n_is_days": cut, "n_oos_days": len(dates) - cut}


def _parallel(tasks: list[dict], workers: int, init_args: tuple, label: str) -> list[dict]:
    results, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=init_args) as ex:
        futs = [ex.submit(_run_task, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r.get("error"):
                print(f"  [錯誤] {r['strategy_name']} {r['params']}: {r['error'].splitlines()[0]}")
            results.append(r)
            if k % max(1, len(tasks) // 10) == 0 or k == len(tasks):
                print(f"  {label}: {k}/{len(tasks)} 完成，耗時 {time.perf_counter() - t0:.1f}s")
    return results


def _select(results: list[dict], metric: str, min_trades: int) -> dict[str, dict]:
    best: dict[str, dict] = {}
    by_strat: dict[str, list] = {}
    for r in results:
        if r.get("metrics"):
            by_strat.setdefault(r["strategy_name"], []).append(r)
    for name, rs in by_strat.items():
        ok = [r for r in rs if r["metrics"]["total_trades"] >= min_trades]
        pool = ok or rs
        key = lambda r: (r["metrics"].get(metric) if r["metrics"].get(metric) is not None else float("-inf"))
        chosen = max(pool, key=key)
        chosen["is_selected"] = 1
        if not ok:
            print(f"  [注意] {name} 沒有任何參數組達到 {min_trades} 筆交易，改選交易數不足的最佳組")
        best[name] = chosen
    return best


def run_experiment(data_cfg: DataConfig = DataConfig(), cost_cfg: CostConfig = CostConfig(),
                   bt_cfg: BacktestConfig = BacktestConfig(), split_cfg: SplitConfig = SplitConfig(),
                   run_cfg: RunConfig = RunConfig()) -> str:
    dbmod.init_db(data_cfg.db_path)
    batch_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    workers = run_cfg.workers or os.cpu_count() or 2
    names = run_cfg.strategies or list(strategies.REGISTRY)
    sp = split_dates(data_cfg.db_path, split_cfg.in_sample_ratio, data_cfg.include_night)
    print(f"批次 {batch_id}｜workers={workers}")
    print(f"樣本內 {sp['is'][0].date()} ~ {sp['is_last'].date()}（{sp['n_is_days']} 交易日）")
    print(f"樣本外 {sp['oos'][0].date()} ~ {sp['oos_last'].date()}（{sp['n_oos_days']} 交易日）")

    # 1) 樣本內格點搜尋
    is_tasks = []
    for n in names:
        for params in strategies.get(n).grid(run_cfg.max_combos_per_strategy):
            is_tasks.append({"strategy": n, "params": params, "split": split_cfg.in_sample_label,
                             "start": sp["is"][0], "end": sp["is"][1]})
    print(f"樣本內：{len(names)} 個策略、共 {len(is_tasks)} 組參數")
    init = (data_cfg, cost_cfg, bt_cfg)
    is_results = _parallel(is_tasks, workers, init, "樣本內")

    # 2) 選參
    best = _select(is_results, run_cfg.select_metric, run_cfg.min_trades_is)

    # 3) 樣本外驗證（同一組參數）
    oos_tasks = [{"strategy": n, "params": {k: v for k, v in r["params"].items() if k != "source_used"},
                  "split": split_cfg.out_sample_label, "start": sp["oos"][0], "end": sp["oos"][1]}
                 for n, r in best.items()]
    oos_results = _parallel(oos_tasks, workers, init, "樣本外")
    for r in oos_results:
        r["is_selected"] = 1

    # 4) 寫入資料庫（只有主進程寫）
    ok = [r for r in is_results + oos_results if r.get("metrics")]
    save_all = run_cfg.save_is_trades == "all"
    dbmod.write_runs(data_cfg.db_path, batch_id, ok, cost_cfg.to_dict(),
                     save_trades_fn=lambda r: save_all or r.get("is_selected", 0) == 1)
    print(f"已寫入 {len(ok)} 筆 backtest_runs（批次 {batch_id}）")

    _print_summary(best, {r["strategy_name"]: r for r in oos_results if r.get("metrics")})
    return batch_id


def _fmt(v, nd=2):
    return "  NULL" if v is None else f"{v:,.{nd}f}"


def _print_summary(best: dict, oos: dict) -> None:
    print("\n=== 樣本內最佳參數 vs 樣本外 ===")
    hdr = f"{'策略':<20}{'IS Sharpe':>10}{'OOS Sharpe':>11}{'IS PF':>8}{'OOS PF':>8}" \
          f"{'IS MDD%':>9}{'OOS MDD%':>9}{'IS筆數':>8}{'OOS筆數':>8}{'OOS淨損益':>14}"
    print(hdr)
    for n, r in best.items():
        im, om = r["metrics"], (oos.get(n) or {}).get("metrics") or {}
        print(f"{n:<20}{_fmt(im['sharpe_ratio']):>10}{_fmt(om.get('sharpe_ratio')):>11}"
              f"{_fmt(im['profit_factor']):>8}{_fmt(om.get('profit_factor')):>8}"
              f"{_fmt(im['mdd'], 1):>9}{_fmt(om.get('mdd'), 1):>9}"
              f"{im['total_trades']:>8}{om.get('total_trades', 0):>8}{_fmt(om.get('net_profit'), 0):>14}")
