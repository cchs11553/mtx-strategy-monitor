"""盤中即時模擬交易（在你的電腦上長時間執行）。

python live_realtime.py                 # 每秒抓報價、每分鐘重算、每 10 分鐘推到 GitHub
python live_realtime.py --no-push       # 只在本機跑，不推 GitHub
python live_realtime.py --push-minutes 5
"""
import argparse
import os

from mtx_bt.live.realtime import RealtimeRunner

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--push-minutes", type=int, default=10)
    a = ap.parse_args()
    RealtimeRunner(os.path.dirname(os.path.abspath(__file__)), push_minutes=a.push_minutes,
                   git_push=not a.no_push).loop()
