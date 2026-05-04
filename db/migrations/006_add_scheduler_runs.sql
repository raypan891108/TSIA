-- 排程任務執行記錄表（F2 最小監控）
CREATE TABLE IF NOT EXISTS scheduler_runs (
    id          SERIAL       PRIMARY KEY,
    job_id      VARCHAR(64)  NOT NULL,
    job_name    VARCHAR(128),
    run_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    status      VARCHAR(16)  NOT NULL,   -- 'success' | 'failure'
    duration_s  FLOAT,
    error_msg   TEXT
);

CREATE INDEX IF NOT EXISTS idx_scheduler_runs_job_run
    ON scheduler_runs(job_id, run_at DESC);
