"""盤中即時模擬交易：每秒抓期交所行情網頁（mis.taifex.com.tw）的小台近月報價。

注意：這是期交所公開行情網頁背後的介面，不是官方 API，格式可能改變、也可能被限制連線頻率。
收盤後 GitHub Actions 會用期交所官方逐筆資料重算，所以網站上的最終結果以官方資料為準。

做法
* 每秒查一次近月小台的「最新成交價 + 累積成交量」。累積量增加代表有新成交，記成一筆 tick。
  （每秒快照會漏掉同一秒內的最高/最低價，所以盤中 K 棒是近似值。）
* tick 依分鐘彙總成 1 分 K。每完成一根 1 分 K，就把「官方歷史 1 分 K + 今天的即時 1 分 K」
  交給 10 個策略重算一次，輸出 docs/data/live_rt.json。
* 每 push_minutes 分鐘把 live_rt.json 與即時 K 棒推到 GitHub（網站自動選用較新的資料）。
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from ..data import db as dbmod
from ..data.continuous import adjust
from ..data.loader import assign_sessions
from . import paper

TPE = timezone(timedelta(hours=8))
URL = "https://mis.taifex.com.tw/futures/api/getQuoteList"
HEADERS = {"Content-Type": "application/json",
           "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/131.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "zh-TW,zh;q=0.9",
           "Origin": "https://mis.taifex.com.tw", "Referer": "https://mis.taifex.com.tw/futures/"}
MONTH_CODE = "ABCDEFGHIJKL"


def now_tpe() -> datetime:
    return datetime.now(TPE).replace(tzinfo=None)


def market_type(t: datetime) -> str | None:
    """'0' 日盤、'1' 夜盤、None 休市（週六 05:00 後到週一 08:45 前也是休市）。"""
    hm = t.hour * 100 + t.minute
    wd = t.weekday()
    if wd < 5 and 845 <= hm < 1346:
        return "0"
    if (wd < 5 and hm >= 1500) or (1 <= wd <= 5 and hm < 501):
        return "1"
    return None


def symbol_to_contract(sym: str, today: datetime) -> str:
    """MXFA7-M → 202701（A=1 月…L=12 月，數字 = 年份個位數）。"""
    code = sym.split("-")[0]
    m = MONTH_CODE.index(code[3]) + 1
    d = int(code[4])
    y = today.year - today.year % 10 + d
    if y < today.year - 1:
        y += 10
    return f"{y}{m:02d}"


MIS_CID = {"MTX": "MXF", "TMF": "TMF", "TX": "TXF"}     # 期交所行情網頁的商品代號


def fetch_near(mtype: str, session: requests.Session, product: str = "MTX") -> dict | None:
    cid = MIS_CID.get(product, product)
    body = {"MarketType": mtype, "SymbolType": "F", "KindID": "1", "CID": cid, "ExpireMonth": "",
            "RowSize": "全部", "PageNo": "", "SortColumn": "", "AscDesc": "A"}
    r = session.post(URL, json=body, headers=HEADERS, timeout=5)
    r.raise_for_status()
    rows = [q for q in r.json()["RtData"]["QuoteList"]
            if q["SymbolID"].startswith(cid) and q["SymbolID"] != f"{cid}-P"]
    if not rows:
        return None
    q = rows[0]                                  # 清單依到期月份排序，第一個月合約 = 近月
    if not q["CLastPrice"] or not q["CTime"]:
        return None
    return {"symbol": q["SymbolID"], "date": q["CDate"], "time": q["CTime"].zfill(6),
            "price": float(q["CLastPrice"]), "cum_volume": float(q["CTotalVolume"] or 0)}


class RealtimeRunner:
    def __init__(self, repo: str, push_minutes: int = 10, git_push: bool = True, poll_seconds: float = 1.0):
        self.repo = repo
        self.push_minutes = push_minutes
        self.git_push = git_push
        self.poll = poll_seconds
        self.rt_dir = os.path.join(repo, "data", "realtime")
        os.makedirs(self.rt_dir, exist_ok=True)
        with open(os.path.join(repo, "live", "config.json"), encoding="utf-8") as f:
            self.product = json.load(f).get("product", "MTX")
        name = "ticks_local.csv" if self.product == "MTX" else f"ticks_local_{self.product}.csv"
        self.tick_path = os.path.join(self.rt_dir, name)                    # 不提交（.gitignore）
        self.bar_path = os.path.join(self.rt_dir, "bars_live.csv")          # 提交，讓網站可重現
        self.http = requests.Session()
        self.fetch_errors = 0          # 連續抓取失敗次數
        self.next_fetch = 0.0          # 失敗後退避：這個時間之前不再抓
        self.last_cum: dict[str, float] = {}
        self.cur_minute = None
        self.last_push = 0.0

    # ---------------- tick 收集
    def record(self, q: dict, mtype: str) -> None:
        key = f"{q['symbol']}|{mtype}"
        prev = self.last_cum.get(key)
        self.last_cum[key] = q["cum_volume"]
        if prev is None:
            return                                   # 第一筆只當基準，不算成交
        dv = q["cum_volume"] - prev
        if dv < 0:                                   # 新時段累積量歸零
            dv = q["cum_volume"]
        if dv <= 0:
            return
        ts = datetime.strptime(q["date"] + q["time"], "%Y%m%d%H%M%S")
        contract = symbol_to_contract(q["symbol"], ts)
        new = not os.path.exists(self.tick_path)
        with open(self.tick_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["datetime", "contract", "price", "qty"])
            w.writerow([ts.strftime("%Y-%m-%d %H:%M:%S"), contract, q["price"], dv])

    # ---------------- 1 分 K 與策略
    def build_bars(self, last_official: pd.Timestamp | None) -> pd.DataFrame:
        if not os.path.exists(self.tick_path):
            return pd.DataFrame()
        t = pd.read_csv(self.tick_path, dtype={"contract": str})
        t["datetime"] = pd.to_datetime(t["datetime"])
        old = t["datetime"] < pd.Timestamp(now_tpe()) - pd.Timedelta(days=5)
        if old.any():                                # 只保留最近 5 天的 tick，避免檔案無限變大
            t = t[~old]
            t.assign(datetime=t["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(self.tick_path, index=False)
        m = t["datetime"].dt.floor("min")
        tod = m - m.dt.normalize()
        cc = (tod == pd.Timedelta(hours=13, minutes=45)) | (tod == pd.Timedelta(hours=5))
        t["minute"] = m.where(~cc, m - pd.Timedelta(minutes=1))
        g = t.groupby("minute")
        bars = pd.DataFrame({"open": g["price"].first(), "high": g["price"].max(), "low": g["price"].min(),
                             "close": g["price"].last(), "volume": g["qty"].sum(),
                             "contract": g["contract"].last()}).reset_index().rename(columns={"minute": "datetime"})
        # 未完成的這一分鐘不算
        bars = bars[bars["datetime"] < pd.Timestamp(now_tpe()).floor("min")]
        bars = assign_sessions(bars)
        if last_official is not None:
            bars = bars[bars["trading_date"] > last_official]
        return bars

    def run_strategies(self) -> dict:
        with open(os.path.join(self.repo, "live", "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = os.path.join(tmp, "rt.db")
            paper.load_repo_data(self.repo, db_path, cfg.get("product", "MTX"))
            k = dbmod.read_kline(db_path)
            last_official = k["trading_date"].max() if len(k) else None
            bars = self.build_bars(last_official)
            if len(bars):
                out = bars.copy()
                out["datetime"] = out["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
                out["trading_date"] = out["trading_date"].dt.strftime("%Y-%m-%d")
                out[paper.BAR_COLS].to_csv(self.bar_path, index=False)
                dbmod.upsert_kline(db_path, bars)
                k = dbmod.read_kline(db_path)
                dbmod.upsert_kline(db_path, adjust(k, "diff", dbmod.read_rollover(db_path)))
            res = paper.run_live(db_path, cfg)
        res["mode"] = "realtime"
        res["realtime_bars"] = int(len(bars))
        with open(os.path.join(self.repo, "docs", "data", "live_rt.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, separators=(",", ":"))
        return res

    def push(self) -> None:
        if not self.git_push:
            return
        git = lambda *a: subprocess.run(["git", "-C", self.repo, *a], capture_output=True, text=True)
        git("add", "docs/data/live_rt.json", "data/realtime/bars_live.csv")
        if git("diff", "--cached", "--quiet").returncode == 0:
            return
        git("commit", "-m", f"盤中即時更新 {now_tpe():%Y-%m-%d %H:%M}")
        code = lambda: git("rev-parse", "HEAD:mtx_bt", "HEAD:live_realtime.py").stdout
        before = code()
        r = git("pull", "--rebase", "-X", "theirs")
        if r.returncode != 0:
            git("rebase", "--abort")
        r = git("push")
        print("  push", "成功" if r.returncode == 0 else f"失敗：{r.stderr.strip()[:200]}")
        if before and code() != before:
            # GitHub 上的程式更新了：結束程式，由 start_realtime.bat 30 秒後用新版重新啟動
            print("  偵測到程式更新，重新啟動以載入新版…")
            raise SystemExit(3)

    # ---------------- 主迴圈
    def loop(self) -> None:
        print("盤中即時模擬交易啟動（Ctrl+C 結束）")
        while True:
            t0 = time.time()
            now = now_tpe()
            mtype = market_type(now)
            if mtype is not None and time.time() >= self.next_fetch:
                try:
                    q = fetch_near(mtype, self.http, self.product)
                    if self.fetch_errors:
                        print(f"{now:%H:%M:%S} 行情恢復（先前連續失敗 {self.fetch_errors} 次）")
                    self.fetch_errors = 0
                    if q:
                        self.record(q, mtype)
                except Exception as e:
                    # 期交所前端（Cloudflare）偶爾回 403/520/連線錯誤：換新連線、指數退避（最多 60 秒），
                    # 不影響每分鐘重算與推送
                    self.fetch_errors += 1
                    wait = min(60, 2 ** min(self.fetch_errors, 6))
                    self.next_fetch = time.time() + wait
                    self.http.close()
                    self.http = requests.Session()
                    if self.fetch_errors <= 3 or self.fetch_errors % 20 == 0:
                        print(f"{now:%H:%M:%S} 抓行情失敗（連續 {self.fetch_errors} 次，{wait} 秒後重試）：{str(e)[:120]}")
            try:
                minute = now.replace(second=0, microsecond=0)
                if self.cur_minute is None:
                    self.cur_minute = minute
                if minute != self.cur_minute:
                    self.cur_minute = minute
                    if mtype is not None or minute.minute % 30 == 0:
                        res = self.run_strategies()
                        tot = sum(s["equity_total"] for s in res["strategies"])
                        print(f"{now:%H:%M:%S} 近月 {res['last_close']:.0f}｜即時 K 棒 {res['realtime_bars']} 根｜{len(res['strategies'])} 策略合計損益 {tot:,.0f}")
                    if time.time() - self.last_push >= self.push_minutes * 60:
                        self.push()
                        self.last_push = time.time()
            except Exception as e:
                print(f"{now:%H:%M:%S} 錯誤：{e}")
                traceback.print_exc(limit=1)
                time.sleep(5)
            time.sleep(max(0.0, self.poll - (time.time() - t0)) if mtype else 20)
