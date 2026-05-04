-- ============================================================
-- Migration 002: 新增四種資料來源
-- 月營收、外資期貨未平倉、新聞情緒、籌碼集中度
-- ============================================================

-- 月營收
CREATE TABLE IF NOT EXISTS monthly_revenue (
    id                  BIGSERIAL     PRIMARY KEY,
    stock_id            INTEGER       NOT NULL REFERENCES stocks(id),
    year                SMALLINT      NOT NULL,
    month               SMALLINT      NOT NULL,
    revenue             BIGINT,                      -- 當月營收（千元）
    revenue_prev_month  BIGINT,
    revenue_prev_year   BIGINT,
    mom_pct             NUMERIC(8,4),                -- 月增率 %
    yoy_pct             NUMERIC(8,4),                -- 年增率 %（主要 ML 特徵）
    cumulative_revenue  BIGINT,
    cumulative_yoy_pct  NUMERIC(8,4),
    created_at          TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_monthly_revenue UNIQUE (stock_id, year, month)
);

-- 市場指標（外資台指期未平倉）
CREATE TABLE IF NOT EXISTS market_indicators (
    id                  BIGSERIAL     PRIMARY KEY,
    date                DATE          NOT NULL UNIQUE,
    futures_oi_long     BIGINT,                      -- 外資多方口數
    futures_oi_short    BIGINT,                      -- 外資空方口數
    futures_oi_net      BIGINT,                      -- 外資淨多口數（主要 ML 特徵）
    created_at          TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);

-- 新聞文章
CREATE TABLE IF NOT EXISTS news_articles (
    id          BIGSERIAL   PRIMARY KEY,
    stock_id    INTEGER     REFERENCES stocks(id),
    date        DATE        NOT NULL,
    title       TEXT        NOT NULL,
    source      VARCHAR(50),
    url         TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 新聞情緒（每股每日彙總，僅監控清單）
CREATE TABLE IF NOT EXISTS news_sentiment (
    id              BIGSERIAL     PRIMARY KEY,
    stock_id        INTEGER       NOT NULL REFERENCES stocks(id),
    date            DATE          NOT NULL,
    article_count   INTEGER,
    sentiment_score NUMERIC(5,3),                    -- -1 ~ 1（主要 ML 特徵）
    created_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_news_sentiment UNIQUE (stock_id, date)
);

-- 籌碼集中度（集保戶，週資料）
CREATE TABLE IF NOT EXISTS shareholder_stats (
    id                  BIGSERIAL     PRIMARY KEY,
    stock_id            INTEGER       NOT NULL REFERENCES stocks(id),
    date                DATE          NOT NULL,
    shareholder_count   INTEGER,
    change_count        INTEGER,                     -- 較前週增減
    change_pct          NUMERIC(8,4),               -- 較前週增減率（主要 ML 特徵，負=集中）
    created_at          TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_shareholder_stats UNIQUE (stock_id, date)
);

CREATE INDEX IF NOT EXISTS idx_monthly_revenue_stock   ON monthly_revenue(stock_id);
CREATE INDEX IF NOT EXISTS idx_monthly_revenue_ym      ON monthly_revenue(year, month);
CREATE INDEX IF NOT EXISTS idx_market_indicators_date  ON market_indicators(date);
CREATE INDEX IF NOT EXISTS idx_news_articles_stock     ON news_articles(stock_id, date);
CREATE INDEX IF NOT EXISTS idx_news_sentiment_stock    ON news_sentiment(stock_id, date);
CREATE INDEX IF NOT EXISTS idx_shareholder_stock       ON shareholder_stats(stock_id, date);
