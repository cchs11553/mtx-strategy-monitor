-- 用法：sqlite3 mtx_backtest.db < sql/examples.sql
.headers on
.mode column

-- 0) 最新批次編號
SELECT batch_id, COUNT(*) AS runs, MIN(created_at) AS created_at
FROM backtest_runs GROUP BY batch_id ORDER BY created_at DESC LIMIT 5;

-- 1) 最新批次：10 個策略在樣本內 / 樣本外的 Sharpe 與賺賠比排名（並排比較）
WITH latest AS (SELECT batch_id FROM backtest_runs ORDER BY run_id DESC LIMIT 1),
sel AS (
    SELECT r.* FROM backtest_runs r JOIN latest l ON r.batch_id = l.batch_id
    WHERE r.is_selected = 1
),
ranked AS (
    SELECT strategy_name, data_split, sharpe_ratio, profit_factor,
           RANK() OVER (PARTITION BY data_split ORDER BY sharpe_ratio DESC)               AS sharpe_rank,
           RANK() OVER (PARTITION BY data_split ORDER BY COALESCE(profit_factor,0) DESC)  AS pf_rank
    FROM sel
)
SELECT i.strategy_name,
       ROUND(i.sharpe_ratio,2) AS is_sharpe,  i.sharpe_rank AS is_rk,
       ROUND(o.sharpe_ratio,2) AS oos_sharpe, o.sharpe_rank AS oos_rk,
       ROUND(i.profit_factor,2) AS is_pf,     i.pf_rank AS is_pf_rk,
       ROUND(o.profit_factor,2) AS oos_pf,    o.pf_rank AS oos_pf_rk,
       o.sharpe_rank - i.sharpe_rank AS rank_drop
FROM ranked i JOIN ranked o
  ON o.strategy_name = i.strategy_name AND o.data_split = 'out_sample_30'
WHERE i.data_split = 'in_sample_70'
ORDER BY o.sharpe_ratio DESC;

-- 2) 同時通過目標（樣本內外 Sharpe > 1.0 且 PF > 1.5）的策略
WITH latest AS (SELECT batch_id FROM backtest_runs ORDER BY run_id DESC LIMIT 1)
SELECT strategy_name,
       MAX(CASE WHEN data_split='in_sample_70'  THEN ROUND(sharpe_ratio,2) END) AS is_sharpe,
       MAX(CASE WHEN data_split='out_sample_30' THEN ROUND(sharpe_ratio,2) END) AS oos_sharpe,
       MAX(CASE WHEN data_split='in_sample_70'  THEN ROUND(profit_factor,2) END) AS is_pf,
       MAX(CASE WHEN data_split='out_sample_30' THEN ROUND(profit_factor,2) END) AS oos_pf
FROM backtest_runs
WHERE batch_id = (SELECT batch_id FROM latest) AND is_selected = 1
GROUP BY strategy_name
HAVING MIN(sharpe_ratio) > 1.0 AND MIN(COALESCE(profit_factor,0)) > 1.5;

-- 3) 參數穩健度：每個策略在樣本內「所有參數組」的 Sharpe 分佈
--    最佳組遠高於中位數 → 很可能只是挑到運氣好的參數
WITH latest AS (SELECT batch_id FROM backtest_runs ORDER BY run_id DESC LIMIT 1)
SELECT strategy_name,
       COUNT(*)                                    AS combos,
       ROUND(MAX(sharpe_ratio),2)                  AS best_sharpe,
       ROUND(AVG(sharpe_ratio),2)                  AS avg_sharpe,
       ROUND(SUM(sharpe_ratio > 0) * 100.0 / COUNT(*),1) AS pct_positive
FROM backtest_runs
WHERE batch_id = (SELECT batch_id FROM latest) AND data_split = 'in_sample_70'
GROUP BY strategy_name ORDER BY avg_sharpe DESC;

-- 4) 某策略樣本外的逐筆交易（看出場原因分佈）
WITH latest AS (SELECT batch_id FROM backtest_runs ORDER BY run_id DESC LIMIT 1)
SELECT r.strategy_name, t.exit_reason, COUNT(*) AS n, ROUND(SUM(t.pnl)) AS pnl, ROUND(AVG(t.pnl)) AS avg_pnl
FROM trade_logs t JOIN backtest_runs r ON r.run_id = t.run_id
WHERE r.batch_id = (SELECT batch_id FROM latest) AND r.data_split = 'out_sample_30'
GROUP BY r.strategy_name, t.exit_reason ORDER BY r.strategy_name, n DESC;
