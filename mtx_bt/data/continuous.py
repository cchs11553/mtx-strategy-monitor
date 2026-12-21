"""連續合約處理：換月跳空調整（價差還原 / 比例還原）。

做法是「向後還原」(back-adjust)：最新合約的價格維持原樣，較舊的價格依各次換月價差平移。
這樣最近的價格就是真實可成交價格，而歷史走勢不會在換月時出現假跳空。

換月價差的來源（優先順序）：
1. mtx_rollover 表中由使用者提供的精確價差（同一時點新、舊合約的價格差）。
2. 若沒有，以「新合約第一根開盤 - 舊合約最後一根收盤」估計。
   注意：這個估計會把換月當下的真實行情也算進去，若能取得新舊合約重疊時段的報價，請填入 mtx_rollover。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_rolls(df: pd.DataFrame) -> pd.DataFrame:
    """找出 contract 欄位改變的位置，回傳估計的換月價差。df 需依 datetime 排序。"""
    chg = df["contract"].ne(df["contract"].shift()) & df.index.to_series().gt(df.index[0])
    idx = np.flatnonzero(chg.values)
    rows = []
    for i in idx:
        old_close = df["close"].iat[i - 1]
        new_open = df["open"].iat[i]
        rows.append({
            "roll_datetime": df["datetime"].iat[i],
            "old_contract": df["contract"].iat[i - 1],
            "new_contract": df["contract"].iat[i],
            "price_gap": float(new_open - old_close),
            "ratio": float(new_open / old_close),
        })
    return pd.DataFrame(rows, columns=["roll_datetime", "old_contract", "new_contract", "price_gap", "ratio"])


def adjust(df: pd.DataFrame, method: str = "diff", rolls: pd.DataFrame | None = None) -> pd.DataFrame:
    """回傳加上 adj_open/adj_high/adj_low/adj_close 欄位的 DataFrame。

    method: 'diff' 價差還原、'ratio' 比例還原、'none' 不還原。
    rolls:  使用者提供的換月表（mtx_rollover），會覆蓋自動偵測的估計值。
    """
    df = df.sort_values("datetime").reset_index(drop=True).copy()
    if method not in {"diff", "ratio", "none"}:
        raise ValueError(f"unknown adjust method: {method}")

    detected = detect_rolls(df)
    if rolls is not None and len(rolls):
        given = rolls.set_index(pd.to_datetime(rolls["roll_datetime"]))
        for k, row in detected.iterrows():
            t = pd.Timestamp(row["roll_datetime"])
            if t in given.index:
                detected.at[k, "price_gap"] = float(given.at[t, "price_gap"])
                r = given.at[t, "ratio"] if "ratio" in given.columns else None
                if r is not None and pd.notna(r):
                    detected.at[k, "ratio"] = float(r)
                else:
                    old = df.loc[df["datetime"] < t, "close"].iloc[-1]
                    detected.at[k, "ratio"] = float((old + detected.at[k, "price_gap"]) / old)

    n = len(df)
    offset = np.zeros(n)
    mult = np.ones(n)
    if method != "none" and len(detected):
        roll_pos = np.searchsorted(df["datetime"].values, pd.to_datetime(detected["roll_datetime"]).values)
        # 向後還原：每次換月之前的所有 K 棒都要加上該次價差（或乘上比例）
        for pos, gap, ratio in zip(roll_pos, detected["price_gap"], detected["ratio"]):
            if method == "diff":
                offset[:pos] += gap
            else:
                mult[:pos] *= ratio

    for c in ["open", "high", "low", "close"]:
        df[f"adj_{c}"] = df[c].values * mult + offset
    return df
