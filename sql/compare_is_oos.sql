-- 比對同一批次中，10 個策略「樣本內選出的參數」在 in_sample_70 與 out_sample_30 的表現與排名。
-- 參數 :batch_id（在 sqlite3 命令列可改成字串常數，或用下方 latest 子查詢）
WITH sel AS (
    SELECT * FROM backtest_runs
    WHERE batch_id = :batch_id AND is_selected = 1
),
ranked AS (
    SELECT strategy_name, data_split, sharpe_ratio, profit_factor, mdd, win_rate, total_trades, net_profit,
           RANK() OVER (PARTITION BY data_split ORDER BY sharpe_ratio DESC)                 AS sharpe_rank,
           RANK() OVER (PARTITION BY data_split ORDER BY COALESCE(profit_factor, 0) DESC)   AS pf_rank
    FROM sel
)
SELECT i.strategy_name                                   AS strategy,
       ROUND(i.sharpe_ratio, 2)                          AS is_sharpe,
       ROUND(o.sharpe_ratio, 2)                          AS oos_sharpe,
       i.sharpe_rank                                     AS is_sharpe_rk,
       o.sharpe_rank                                     AS oos_sharpe_rk,
       ROUND(i.profit_factor, 2)                         AS is_pf,
       ROUND(o.profit_factor, 2)                         AS oos_pf,
       i.pf_rank                                         AS is_pf_rk,
       o.pf_rank                                         AS oos_pf_rk,
       ROUND(o.mdd, 1)                                   AS oos_mdd_pct,
       o.total_trades                                    AS oos_trades,
       ROUND(o.net_profit)                               AS oos_net,
       -- 樣本外 Sharpe 保留率：越接近 1 代表參數越不像過度擬合
       CASE WHEN i.sharpe_ratio > 0 THEN ROUND(o.sharpe_ratio / i.sharpe_ratio, 2) END AS sharpe_keep,
       -- 達標：樣本外 Sharpe > 1 且 PF > 1.5；交易數少於 30 筆時只標 few_trades，不算通過
       CASE WHEN o.total_trades < 30 THEN 'few_trades'
            WHEN o.sharpe_ratio > 1.0 AND COALESCE(o.profit_factor, 0) > 1.5 THEN 'PASS'
            ELSE '' END                                  AS oos_target
FROM ranked i
JOIN ranked o ON o.strategy_name = i.strategy_name AND o.data_split = 'out_sample_30'
WHERE i.data_split = 'in_sample_70'
ORDER BY o.sharpe_ratio DESC;
