-- Migration 003: 加入 (stock_id, date) 複合索引
-- 解決 ML 訓練 SQL 與預測 API 的全表掃描問題
-- 執行方式：psql -U $POSTGRES_USER -d $POSTGRES_DB -f 003_add_composite_indexes.sql

-- daily_prices：最高頻查詢（每次預測抓 270 筆）
CREATE INDEX IF NOT EXISTS idx_daily_prices_stock_date
    ON daily_prices(stock_id, date DESC);

-- technical_indicators：ML 訓練主要 JOIN 對象
CREATE INDEX IF NOT EXISTS idx_technical_indicators_stock_date
    ON technical_indicators(stock_id, date DESC);

-- institutional_investors：法人資料 JOIN
CREATE INDEX IF NOT EXISTS idx_institutional_investors_stock_date
    ON institutional_investors(stock_id, date DESC);

-- price_labels：訓練標籤 JOIN
CREATE INDEX IF NOT EXISTS idx_price_labels_stock_date
    ON price_labels(stock_id, date);

-- news_sentiment：v4/v5/v6 LATERAL JOIN
CREATE INDEX IF NOT EXISTS idx_news_sentiment_stock_date
    ON news_sentiment(stock_id, date DESC);

-- monthly_revenue：v4/v5/v6 LATERAL JOIN（依 year, month 取最新）
CREATE INDEX IF NOT EXISTS idx_monthly_revenue_stock_year_month
    ON monthly_revenue(stock_id, year DESC, month DESC);

-- shareholder_stats：v4/v5/v6 LATERAL JOIN（取最新日期）
CREATE INDEX IF NOT EXISTS idx_shareholder_stats_stock_date
    ON shareholder_stats(stock_id, date DESC);
