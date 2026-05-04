-- ============================================================
-- TSIA 資料庫初始化 Schema
-- 版本：v1.1
-- 建立日期：2026-04-19
-- ============================================================

-- ============================================================
-- 1. stocks — 股票基本資料
-- ============================================================
CREATE TABLE IF NOT EXISTS stocks (
    id          SERIAL PRIMARY KEY,
    stock_code  VARCHAR(10)  NOT NULL,
    stock_name  VARCHAR(50)  NOT NULL,
    market      VARCHAR(10)  NOT NULL CHECK (market IN ('TWSE', 'OTC')),
    industry    VARCHAR(50),
    listing_date DATE,
    is_active   BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_stocks_code UNIQUE (stock_code)
);

-- ============================================================
-- 2. daily_prices — 每日收盤股價 (OHLCV)
-- ============================================================
CREATE TABLE IF NOT EXISTS daily_prices (
    id          BIGSERIAL PRIMARY KEY,
    stock_id    INTEGER      NOT NULL REFERENCES stocks(id),
    date        DATE         NOT NULL,
    open        NUMERIC(10,2) NOT NULL,
    high        NUMERIC(10,2) NOT NULL,
    low         NUMERIC(10,2) NOT NULL,
    close       NUMERIC(10,2) NOT NULL,
    volume      BIGINT        NOT NULL,
    turnover    BIGINT,
    change      NUMERIC(10,2),
    change_pct  NUMERIC(6,2),
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_daily_prices UNIQUE (stock_id, date)
);

CREATE INDEX IF NOT EXISTS idx_daily_prices_date
    ON daily_prices (date);

-- ============================================================
-- 3. institutional_investors — 三大法人買賣超
-- ============================================================
CREATE TABLE IF NOT EXISTS institutional_investors (
    id           BIGSERIAL PRIMARY KEY,
    stock_id     INTEGER   NOT NULL REFERENCES stocks(id),
    date         DATE      NOT NULL,
    foreign_buy  BIGINT    NOT NULL DEFAULT 0,
    foreign_sell BIGINT    NOT NULL DEFAULT 0,
    foreign_net  BIGINT    NOT NULL DEFAULT 0,
    trust_buy    BIGINT    NOT NULL DEFAULT 0,
    trust_sell   BIGINT    NOT NULL DEFAULT 0,
    trust_net    BIGINT    NOT NULL DEFAULT 0,
    dealer_buy   BIGINT    NOT NULL DEFAULT 0,
    dealer_sell  BIGINT    NOT NULL DEFAULT 0,
    dealer_net   BIGINT    NOT NULL DEFAULT 0,
    total_net    BIGINT    NOT NULL DEFAULT 0,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_institutional_investors UNIQUE (stock_id, date)
);

CREATE INDEX IF NOT EXISTS idx_institutional_investors_date
    ON institutional_investors (date);

-- ============================================================
-- 4. fundamentals — 基本面資料（季度）
-- ============================================================
CREATE TABLE IF NOT EXISTS fundamentals (
    id               BIGSERIAL PRIMARY KEY,
    stock_id         INTEGER      NOT NULL REFERENCES stocks(id),
    year             SMALLINT     NOT NULL,
    quarter          SMALLINT     NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    eps              NUMERIC(8,2),
    eps_yoy          NUMERIC(6,2),
    revenue          BIGINT,
    revenue_yoy      NUMERIC(6,2),
    gross_margin     NUMERIC(6,2),
    operating_margin NUMERIC(6,2),
    net_margin       NUMERIC(6,2),
    pe_ratio         NUMERIC(8,2),
    pb_ratio         NUMERIC(8,2),
    dividend_yield   NUMERIC(6,2),
    dividend         NUMERIC(8,2),
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_fundamentals UNIQUE (stock_id, year, quarter)
);

-- ============================================================
-- 5. technical_indicators — 技術指標（ML 特徵）
-- ============================================================
CREATE TABLE IF NOT EXISTS technical_indicators (
    id             BIGSERIAL PRIMARY KEY,
    stock_id       INTEGER       NOT NULL REFERENCES stocks(id),
    date           DATE          NOT NULL,
    -- 移動平均
    ma5            NUMERIC(10,2),
    ma10           NUMERIC(10,2),
    ma20           NUMERIC(10,2),
    ma60           NUMERIC(10,2),
    ma5_slope      NUMERIC(8,4),
    ma20_slope     NUMERIC(8,4),
    price_to_ma20  NUMERIC(8,4),
    -- RSI
    rsi14          NUMERIC(6,2),
    -- MACD
    macd           NUMERIC(10,4),
    macd_signal    NUMERIC(10,4),
    macd_hist      NUMERIC(10,4),
    -- 布林通道
    bb_upper       NUMERIC(10,2),
    bb_mid         NUMERIC(10,2),
    bb_lower       NUMERIC(10,2),
    bb_width       NUMERIC(8,4),
    bb_position    NUMERIC(6,4),
    -- KD
    k_value        NUMERIC(6,2),
    d_value        NUMERIC(6,2),
    kd_diff        NUMERIC(6,2),
    -- 量能
    volume_ma5     BIGINT,
    volume_ratio   NUMERIC(8,4),
    -- 波動度
    atr14          NUMERIC(10,2),
    created_at     TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_technical_indicators UNIQUE (stock_id, date)
);

CREATE INDEX IF NOT EXISTS idx_technical_indicators_date
    ON technical_indicators (date);

-- ============================================================
-- 6. price_labels — 短期漲幅標籤（ML 標籤）
-- ============================================================
CREATE TABLE IF NOT EXISTS price_labels (
    id              BIGSERIAL PRIMARY KEY,
    stock_id        INTEGER       NOT NULL REFERENCES stocks(id),
    date            DATE          NOT NULL,
    close_t0        NUMERIC(10,2) NOT NULL,
    high_t1         NUMERIC(10,2),
    high_t2         NUMERIC(10,2),
    high_t3         NUMERIC(10,2),
    max_return_3d   NUMERIC(8,4),
    label           SMALLINT      CHECK (label IN (0, 1)),
    is_filled       BOOLEAN       NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    filled_at       TIMESTAMPTZ,
    CONSTRAINT uq_price_labels UNIQUE (stock_id, date)
);

CREATE INDEX IF NOT EXISTS idx_price_labels_date
    ON price_labels (date);

CREATE INDEX IF NOT EXISTS idx_price_labels_is_filled
    ON price_labels (is_filled)
    WHERE is_filled = FALSE;

-- ============================================================
-- 7. screener_strategies — 動態篩選策略
-- ============================================================
CREATE TABLE IF NOT EXISTS screener_strategies (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(100) NOT NULL,
    description TEXT,
    conditions  JSONB        NOT NULL,
    is_active   BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ============================================================
-- 8. screener_results — 每日篩選結果
-- ============================================================
CREATE TABLE IF NOT EXISTS screener_results (
    id                  BIGSERIAL PRIMARY KEY,
    strategy_id         INTEGER     NOT NULL REFERENCES screener_strategies(id),
    stock_id            INTEGER     NOT NULL REFERENCES stocks(id),
    date                DATE        NOT NULL,
    matched_conditions  JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_screener_results UNIQUE (strategy_id, stock_id, date)
);

CREATE INDEX IF NOT EXISTS idx_screener_results_strategy_date
    ON screener_results (strategy_id, date);

-- ============================================================
-- 9. gpt_reports — GPT 分析報告
-- ============================================================
CREATE TABLE IF NOT EXISTS gpt_reports (
    id                BIGSERIAL PRIMARY KEY,
    stock_id          INTEGER     NOT NULL REFERENCES stocks(id),
    date              DATE        NOT NULL,
    model             VARCHAR(50) NOT NULL,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    report            TEXT        NOT NULL,
    summary           TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_gpt_reports UNIQUE (stock_id, date)
);

-- ============================================================
-- 輔助函數：自動更新 updated_at
-- ============================================================
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_stocks_updated_at
    BEFORE UPDATE ON stocks
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

CREATE TRIGGER trg_screener_strategies_updated_at
    BEFORE UPDATE ON screener_strategies
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

-- ============================================================
-- 完成
-- ============================================================
