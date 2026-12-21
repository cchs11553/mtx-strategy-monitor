"""小台指期貨（MTX）多策略並行回測系統 — 命令列入口。

用法：
  python main.py mock   [--db mtx_backtest.db] [--start 2019-01-02] [--end 2025-12-31] [--night]
  python main.py import data.csv [--db ...] [--adjust diff|ratio|none] [--label start|end]
  python main.py fetch  [--db mtx_real.db]     # 抓期交所真實小台（每天跑一次即可累積）
  python main.py run    [--db ...] [--workers 4] [--strategies turtle,orb] [--fee 25] [--slip 1]
  python main.py report [--db ...] [--batch BATCH_ID]
  python main.py list
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from mtx_bt import strategies
from mtx_bt.config import BacktestConfig, CostConfig, DataConfig, RunConfig, SplitConfig
from mtx_bt.data import loader
from mtx_bt.data.mock_generator import build_mock_db
from mtx_bt.runner.parallel import run_experiment


def cmd_mock(a):
    n = build_mock_db(a.db, a.start, a.end, include_night=a.night, seed=a.seed, adjust_method=a.adjust)
    print(f"已產生 {n:,} 根模擬 1 分 K → {a.db}")


def cmd_import(a):
    n = loader.import_csv(a.csv, a.db, adjust_method=a.adjust, label=a.label, bar_minutes=a.bar_minutes)
    print(f"已匯入 {n:,} 根 K 線 → {a.db}")


def cmd_fetch(a):
    from mtx_bt.data import taifex
    new = taifex.update(a.db, archive_dir=a.archive or None, adjust_method=a.adjust)
    print(f"新增 {len(new)} 個交易日" + (f"：{new[0]} ~ {new[-1]}" if new else "（已是最新）"))


def cmd_run(a):
    run_experiment(
        DataConfig(db_path=a.db, include_night=a.night, adjust_method=a.adjust),
        CostConfig(fee_per_side=a.fee, slippage_points=a.slip),
        BacktestConfig(initial_capital=a.capital),
        SplitConfig(in_sample_ratio=a.is_ratio),
        RunConfig(workers=a.workers, min_trades_is=a.min_trades, select_metric=a.metric,
                  max_combos_per_strategy=a.max_combos, save_is_trades=a.save_is_trades,
                  strategies=[s for s in a.strategies.split(",") if s] if a.strategies else []),
    )


def cmd_report(a):
    sql = (Path(__file__).parent / "sql" / "compare_is_oos.sql").read_text(encoding="utf-8")
    with sqlite3.connect(a.db) as conn:
        batch = a.batch or conn.execute("SELECT batch_id FROM backtest_runs ORDER BY run_id DESC LIMIT 1").fetchone()[0]
        df = pd.read_sql_query(sql, conn, params={"batch_id": batch})
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"批次 {batch}")
    print(df.to_string(index=False))


def cmd_list(a):
    for i, (n, cls) in enumerate(strategies.REGISTRY.items(), 1):
        print(f"{i:>2}. {n:<20} 週期={cls.timeframe:<6} 當沖={'是' if cls.intraday else '否'}"
              f"  參數組數={len(cls.grid())}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="小台多策略並行回測")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--db", default="mtx_backtest.db")
        p.add_argument("--adjust", default="diff", choices=["diff", "ratio", "none"], help="換月還原方式")

    p = sub.add_parser("mock", help="產生模擬資料")
    common(p)
    p.add_argument("--start", default="2019-01-02")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--night", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_mock)

    p = sub.add_parser("import", help="匯入 1 分 K CSV")
    common(p)
    p.add_argument("csv")
    p.add_argument("--label", default="start", choices=["start", "end"], help="K 棒時間是起始或結束時間")
    p.add_argument("--bar-minutes", type=int, default=1)
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("fetch", help="從期交所下載最近 30 個交易日的真實小台逐筆，轉成 1 分 K")
    common(p)
    p.add_argument("--archive", default="tick_archive", help="MTX 逐筆歸檔資料夾（空字串=不存）")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("run", help="執行樣本內格點搜尋 + 樣本外驗證")
    common(p)
    p.add_argument("--night", action="store_true", help="納入夜盤（預設只用日盤）")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--strategies", default="", help="逗號分隔，空白=全部")
    p.add_argument("--fee", type=float, default=25.0, help="單邊手續費（元）")
    p.add_argument("--slip", type=float, default=1.0, help="單邊滑價（點）")
    p.add_argument("--capital", type=float, default=500_000.0, help="初始資金（MDD%% 基準）")
    p.add_argument("--is-ratio", type=float, default=0.7)
    p.add_argument("--min-trades", type=int, default=30)
    p.add_argument("--metric", default="sharpe_ratio", choices=["sharpe_ratio", "profit_factor", "net_profit"])
    p.add_argument("--max-combos", type=int, default=200)
    p.add_argument("--save-is-trades", default="selected", choices=["selected", "all"])
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="比較樣本內外排名")
    common(p)
    p.add_argument("--batch", default="")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("list", help="列出策略")
    p.set_defaults(func=cmd_list)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
