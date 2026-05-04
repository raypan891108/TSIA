-- 多帳號使用者表
CREATE TABLE IF NOT EXISTS users (
    id              SERIAL        PRIMARY KEY,
    username        VARCHAR(64)   UNIQUE NOT NULL,
    email           VARCHAR(255)  UNIQUE,
    password_hash   VARCHAR(255)  NOT NULL,
    role            VARCHAR(16)   NOT NULL DEFAULT 'viewer',  -- 'admin' | 'viewer'
    is_active       BOOLEAN       NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    last_login      TIMESTAMPTZ,
    failed_attempts SMALLINT      NOT NULL DEFAULT 0,   -- 連續登入失敗次數
    locked_until    TIMESTAMPTZ                         -- 帳號鎖定到期時間（NULL = 未鎖定）
);

CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
