-- 004_add_finbert_columns.sql
-- 在 news_sentiment 表新增 FinBERT 評分欄位（V7 模型特徵來源）

ALTER TABLE news_sentiment
    ADD COLUMN IF NOT EXISTS finbert_score    NUMERIC(5,4),  -- positive - negative，-1 ~ 1
    ADD COLUMN IF NOT EXISTS finbert_positive NUMERIC(5,4),  -- 正向機率 0 ~ 1
    ADD COLUMN IF NOT EXISTS finbert_neutral  NUMERIC(5,4),  -- 中性機率 0 ~ 1
    ADD COLUMN IF NOT EXISTS finbert_negative NUMERIC(5,4);  -- 負向機率 0 ~ 1

COMMENT ON COLUMN news_sentiment.finbert_score    IS 'FinBERT 情緒分數（正向機率 - 負向機率），-1~1';
COMMENT ON COLUMN news_sentiment.finbert_positive IS 'FinBERT 正向機率，0~1';
COMMENT ON COLUMN news_sentiment.finbert_neutral  IS 'FinBERT 中性機率，0~1';
COMMENT ON COLUMN news_sentiment.finbert_negative IS 'FinBERT 負向機率，0~1';

-- 可用於過濾「有 FinBERT 評分」的記錄
CREATE INDEX IF NOT EXISTS idx_news_sentiment_finbert
    ON news_sentiment(stock_id, date)
    WHERE finbert_score IS NOT NULL;
