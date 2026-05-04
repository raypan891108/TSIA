-- 005_add_prediction_log.sql
-- 每日預測記錄表，用於事後驗證模型準確率與自動調優

CREATE TABLE IF NOT EXISTS prediction_log (
    id               BIGSERIAL PRIMARY KEY,
    stock_id         INTEGER     NOT NULL REFERENCES stocks(id),
    prediction_date  DATE        NOT NULL,   -- 預測當日（T）
    model_version    SMALLINT    NOT NULL,   -- 5 / 6 / 7
    probability      NUMERIC(6,4) NOT NULL,  -- 模型輸出機率 0~1
    score            NUMERIC(5,1),           -- probability * 100
    signal           VARCHAR(20),            -- 強烈看漲 / 看漲 / 中性 / 看跌 / 偏弱

    -- T+3 驗證結果（由 job_validate_predictions 回填）
    actual_return_1d     NUMERIC(8,4),       -- T+1 日漲跌幅
    actual_max_return_3d NUMERIC(8,4),       -- T+1~T+3 最大漲幅（對應 price_labels）
    actual_label         SMALLINT,           -- 1 = 漲超 3%，0 = 未達
    validated_at         DATE,               -- 回填驗證日期

    CONSTRAINT uq_prediction_log UNIQUE (stock_id, prediction_date, model_version)
);

CREATE INDEX IF NOT EXISTS idx_prediction_log_date_model
    ON prediction_log(prediction_date DESC, model_version);

CREATE INDEX IF NOT EXISTS idx_prediction_log_pending
    ON prediction_log(prediction_date, model_version)
    WHERE validated_at IS NULL;

COMMENT ON TABLE prediction_log IS
    '每日預測記錄：V5/V6/V7 預測機率 + 3日後實際結果，供滾動驗證與自動調優使用';
