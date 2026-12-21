"""每日模擬交易更新：抓期交所新資料 → 10 策略前進測試 → 輸出 docs/data/live.json。

python live_update.py            # 抓資料 + 跑策略
python live_update.py --no-fetch # 只用現有資料重跑（改參數後用）
"""
import argparse
import os

from mtx_bt.live.paper import update_and_run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    r = update_and_run(os.path.dirname(os.path.abspath(__file__)), fetch=not a.no_fetch)
    print(f"資料 {r['data_start']} ~ {r['data_end']}（{r['n_days']} 天），新增 {len(r['new_days'])} 天")
    for s in r["strategies"]:
        pos = s["position"]
        p = "空手" if not pos else ("多單" if pos["direction"] == 1 else "空單") + f" @{pos['entry_price']:.0f}"
        print(f"  {s['label']:<16} 累積 {s['equity_total']:>10,.0f}  今日 {s['last_day_pnl']:>9,.0f}  {p}")
