-- 模型重訓記錄表
CREATE TABLE IF NOT EXISTS retrain_log (
    id             SERIAL       PRIMARY KEY,
    model_version  SMALLINT     NOT NULL,
    triggered_at   TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    reason         VARCHAR(64),           -- 'critical_degradation' | 'weekly_schedule' | 'manual'
    status         VARCHAR(32)  NOT NULL, -- 'running' | 'success' | 'failed'
    old_auc        FLOAT,
    old_precision  FLOAT,
    duration_s     FLOAT,
    error_msg      TEXT
);

CREATE INDEX IF NOT EXISTS idx_retrain_log_version_time
    ON retrain_log(model_version, triggered_at DESC);
