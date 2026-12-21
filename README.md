# 小台指期貨（MTX）多策略並行回測與驗證系統

一次並行回測 10 個策略：在樣本內（前 70% 交易日）做參數格點搜尋、選出最佳參數，
再用**同一組參數**跑樣本外（後 30%），結果全部寫入 SQLite。

## 快速開始

```bash
pip install pandas numpy            # Python 3.10+
python main.py mock                 # 產生 2019–2025 模擬 1 分 K（約 53 萬根，數秒）
python main.py run                  # 10 策略 × 179 組參數並行回測（4 核約 10 秒）
python main.py report               # 比較樣本內外 Sharpe / PF 排名
python -m unittest discover -s tests -v   # 成本、撮合、換月、未來函數檢查
```

匯入真實資料：

```bash
python main.py import mtx_1min.csv --adjust diff      # CSV 欄位：datetime,open,high,low,close,volume,contract
python main.py run --fee 25 --slip 1 --capital 500000 # 成本與本金都可調
python main.py run --night                            # 納入夜盤
python main.py run --strategies turtle,orb --workers 8
```

## 專案結構

```
mtx_backtest/
├── main.py                     # 命令列入口：mock / import / run / report / list
├── mtx_bt/
│   ├── config.py               # 契約規格、成本、切分比例、執行參數
│   ├── data/                   # 資料層
│   │   ├── db.py               #   SQLite 建表與讀寫（只有主進程寫入）
│   │   ├── loader.py           #   CSV 匯入、日夜盤 / 交易日歸屬、重採樣、DataStore
│   │   ├── continuous.py       #   連續合約換月還原（價差 / 比例）
│   │   └── mock_generator.py   #   模擬 K 線產生器
│   ├── engine/                 # 回測引擎層
│   │   ├── backtester.py       #   逐根撮合：次根開盤成交、盤中停損、當沖強平、轉倉成本
│   │   ├── costs.py            #   手續費、期交稅、滑價
│   │   └── metrics.py          #   勝率、PF、MDD%、Sharpe…
│   ├── strategies/             # 策略庫（REGISTRY 註冊）
│   │   ├── base.py             #   Strategy 基底類別與格點產生
│   │   ├── indicators.py       #   EMA/ATR/RSI/MACD/布林/ADX/VWAP
│   │   ├── trend.py            #   1 海龜、2 雙均線+濾網、6 MACD+EMA、8 ADX 切換
│   │   ├── breakout.py         #   3 ORB、4 Dual Thrust
│   │   ├── reversion.py        #   5 布林、9 RSI、10 VWAP
│   │   └── flow.py             #   7 三大法人籌碼（含量價代理）
│   └── runner/parallel.py      # ProcessPoolExecutor 並行、選參、樣本外驗證、寫庫
├── sql/
│   ├── compare_is_oos.sql      # report 指令用的排名比對查詢
│   └── examples.sql            # 其他常用查詢
└── tests/test_core.py
```

## 資料表

| 表 | 用途 |
|---|---|
| `mtx_kline` | 1 分 K。原始價 `open..close` + 還原價 `adj_*` + `contract`、`trading_date`、`session` |
| `mtx_rollover` | （選填）精確換月價差。沒有時用換月跳空估計 |
| `mtx_institutional` | （選填）外資期貨未平倉淨口數、現貨買賣超 |
| `backtest_runs` | 每組策略參數的績效摘要；`batch_id` 分批次，`is_selected=1` 為被選中的參數 |
| `trade_logs` | 逐筆交易（原始價、淨損益、手續費+稅、出場原因） |

## 重要規則與假設

1. **撮合**：第 i 根收盤產生訊號 → 第 i+1 根開盤成交（含滑價）。
2. **停損**：場內觸價單，盤中觸及以停損價成交，跳空穿越則以開盤價成交，再扣滑價。
3. **當沖**（ORB、Dual Thrust、VWAP）：時段最後一根開盤強制平倉，倒數第二根收盤後不開新倉。
4. **期交稅**：原始價 × 50 × 0.00002，每口每邊四捨五入；手續費單邊 25 元；滑價單邊 1 點。
5. **換月**：預設價差還原（最新合約為真實價）。持倉跨換月會加收一次轉倉成本。
6. **交易日**：夜盤（15:00–05:00）歸屬下一個交易日；預設只用日盤 08:45–13:45。
7. **樣本內外**：依交易日切 70/30。樣本外的指標可借用樣本內資料暖機，但只計算樣本外交易；
   樣本內回測完全看不到樣本外資料。
8. **選參**：樣本內 Sharpe 最高、且交易數 ≥ 30 的參數組。
9. **績效**：固定 1 口；MDD% 以「50 萬本金 + 累積損益」為權益；Sharpe = 日損益/本金 的年化（√252）。
   PF 在沒有虧損交易時存 NULL。
10. **法人資料**：交易日 15:00 後才公佈，策略一律落後一日使用。

## 新增策略

```python
# mtx_bt/strategies/my_strategy.py
from .base import Strategy, NAN
class MyStrategy(Strategy):
    name = "my_strategy"; timeframe = "15min"; intraday = False
    default_params = {"n": 20}
    param_grid = {"n": [10, 20, 40]}
    def prepare(self, df, store=None):       # 向量化算指標
        self.c = self.arr(df["close"]); self.ma = self.arr(df["close"].rolling(self.p["n"]).mean())
    def on_bar(self, i, pos, entry_price, entry_i):   # 回傳 (目標部位, 停損價)
        if self.ma[i] != self.ma[i]: return 0, NAN
        return (1 if self.c[i] > self.ma[i] else -1), NAN
```

然後在 `strategies/__init__.py` 的 `REGISTRY` 加上 `MyStrategy`。

## 注意

* 模擬資料是隨機漫步，跑出來的績效沒有意義，只用來驗證流程。
* 格點搜尋組合越多越容易挑到「運氣好」的參數；請搭配 `sql/examples.sql` 第 3 段看
  參數穩健度（所有參數組的平均 Sharpe 與正報酬比例），而不只看最佳組。

## 模擬交易監控網站（GitHub Pages）

* `live/config.json`：前進測試起始日、每策略起始資金（預設 1,000 萬）、成本、各策略固定參數（空白 = 預設參數）。
* `live_update.py`：抓期交所新交易日 → 存進 `data/bars/MTX_1min_YYYY-MM.csv.gz` → 10 策略模擬交易 → 輸出 `docs/data/live.json`。
* `.github/workflows/daily-update.yml`：週一到週五台北 18:50（22:20 補跑）自動執行並提交結果。
* `docs/index.html`：監控網站，在 repo 設定 Pages 來源為 `main` 分支的 `/docs`。
* 期交所只保留 30 個交易日，自動更新停擺超過 30 天會造成資料缺口。

## 在新電腦上安裝盤中即時程式（Windows）

到 GitHub 下載 [`setup_windows.bat`](setup_windows.bat)（Raw → 另存新檔）後雙擊執行。它會安裝 Python / Git、下載專案、
設定推送權限、建立登入自動執行的捷徑並立即啟動。**同一時間只讓一台電腦執行即時程式**，避免兩台同時推送。
