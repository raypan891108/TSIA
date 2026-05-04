"""
TSIA ML 預測模組
載入已訓練模型，對單支或多支股票進行預測評分

使用方式：
    python -m ml.predict --code 2330
    python -m ml.predict --watchlist        # 預測全部監控清單
    python -m ml.predict --all --top 20     # 預測全部 406 支，取前 20
"""
import argparse
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger(__name__)

MODEL_PATH_V1 = Path(__file__).parent / 'models' / 'lgbm_baseline.pkl'
MODEL_PATH_V2 = Path(__file__).parent / 'models' / 'lgbm_v2.pkl'
MODEL_PATH_V3 = Path(__file__).parent / 'models' / 'lgbm_v3.pkl'
MODEL_PATH_V4 = Path(__file__).parent / 'models' / 'lgbm_v4.pkl'
MODEL_PATH_V5 = Path(__file__).parent / 'models' / 'lgbm_v5.pkl'
MODEL_PATH_V6 = Path(__file__).parent / 'models' / 'lgbm_v6.pkl'
MODEL_PATH_V7 = Path(__file__).parent / 'models' / 'lgbm_v7.pkl'

_artifacts: dict = {}

_VERSION_PATHS = {1: MODEL_PATH_V1, 2: MODEL_PATH_V2, 3: MODEL_PATH_V3,
                  4: MODEL_PATH_V4, 5: MODEL_PATH_V5, 6: MODEL_PATH_V6,
                  7: MODEL_PATH_V7}
_VERSION_CMDS  = {
    1: 'python -m ml.train',
    2: 'python -m ml.train_v2',
    3: 'python -m ml.train_v3',
    4: 'python -m ml.train_v4',
    5: 'python -m ml.train_v5',
    6: 'python -m ml.train_v6',
    7: 'python -m ml.train_v7',
}


def _load_artifact(version: int = 1) -> dict:
    path = _VERSION_PATHS.get(version, MODEL_PATH_V1)
    if not path.exists():
        cmd = _VERSION_CMDS.get(version, 'python -m ml.train')
        raise FileNotFoundError(f'找不到模型 v{version}，請先執行：{cmd}')
    mtime = path.stat().st_mtime
    cached = _artifacts.get(version)
    if cached and cached.get('_mtime') == mtime:
        return cached
    artifact = joblib.load(path)
    artifact['_mtime'] = mtime
    _artifacts[version] = artifact
    return artifact


def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def _apply_scaler(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for col, std in stats.items():
        if col in df.columns:
            df[col] = df[col] / std
    return df


def _prob_to_signal(prob: float) -> str:
    if prob >= 0.60:
        return '強烈看漲'
    if prob >= 0.55:
        return '看漲'
    if prob <= 0.40:
        return '看跌'
    if prob <= 0.45:
        return '偏弱'
    return '中性'


def predict_stock(stock_code: str, target_date: str = None, model_version: int = 1) -> dict:
    """
    預測指定股票的 3 日漲幅機率。
    model_version=2/3/4/5 使用對應版本模型。
    """
    if model_version == 7:
        return _predict_stock_v7(stock_code, target_date)
    if model_version == 6:
        return _predict_stock_v6(stock_code, target_date)
    if model_version == 5:
        return _predict_stock_v5(stock_code, target_date)
    if model_version == 4:
        return _predict_stock_v4(stock_code, target_date)
    if model_version == 3:
        return _predict_stock_v3(stock_code, target_date)
    if model_version == 2:
        return _predict_stock_v2(stock_code, target_date)

    artifact     = _load_artifact(1)
    model        = artifact['model']
    scaler_stats = artifact['scaler_stats']
    features     = artifact['features']

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            extra_filter = 'AND ti.date = %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            cur.execute(f"""
                SELECT
                    ti.date,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14,
                    ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                WHERE s.stock_code = %s
                {extra_filter}
                ORDER BY ti.date DESC
                LIMIT 1
            """, params)
            row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        raise ValueError(f'找不到 {stock_code} 的技術指標資料')

    X = pd.DataFrame([dict(row)])
    X = X.astype({col: float for col in features if col in X.columns})
    X = _apply_scaler(X, scaler_stats)

    missing = [f for f in features if f not in X.columns]
    if missing:
        raise ValueError(f'缺少特徵欄位：{missing}')

    prob  = float(model.predict_proba(X[features])[0][1])
    score = round(prob * 100, 1)
    return {
        'stock_code':  stock_code,
        'date':        str(row['date']),
        'probability': round(prob, 4),
        'score':       score,
        'signal':      _prob_to_signal(prob),
    }


def _predict_stock_v2(stock_code: str, target_date: str = None) -> dict:
    """v2 模型預測：載入 25 筆歷史資料，在 Python 端計算 lag/rolling/sector 特徵"""
    artifact     = _load_artifact(2)
    lgbm_model   = artifact['lgbm_model']
    xgb_model    = artifact['xgb_model']
    scaler_stats = artifact['scaler_stats']
    features     = artifact['features']
    lag_cols     = artifact['lag_cols']
    lag_days     = artifact['lag_days']
    roll_cols    = artifact['roll_cols']
    roll_windows = artifact['roll_windows']
    w            = artifact['blend_weight']

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            # 取最近 25 筆（lag 最多 10 日，多抓緩衝）
            date_filter = 'AND ti.date <= %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            cur.execute(f"""
                SELECT s.industry, ti.date, dp.close,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14, ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = ti.stock_id AND dp.date = ti.date
                WHERE s.stock_code = %s {date_filter}
                ORDER BY ti.date DESC LIMIT 25
            """, params)
            rows = cur.fetchall()
        if not rows:
            raise ValueError(f'找不到 {stock_code} 的資料')

        industry = rows[0]['industry']

        # 取同產業近 15 日收盤（計算 sector momentum）
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s2.stock_code, dp.date, dp.close
                FROM daily_prices dp
                JOIN stocks s2 ON s2.id = dp.stock_id
                WHERE s2.industry = %s
                  AND dp.date >= (
                      SELECT date FROM daily_prices dp2
                      JOIN stocks s3 ON s3.id = dp2.stock_id
                      WHERE s3.stock_code = %s
                      ORDER BY dp2.date DESC LIMIT 1 OFFSET 9
                  )
                ORDER BY s2.stock_code, dp.date
            """, [industry, stock_code])
            sector_rows = cur.fetchall()
    finally:
        conn.close()

    # 轉 DataFrame（rows 是 DESC，reverse 成 ASC）
    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df['date'] = pd.to_datetime(df['date'])
    float_cols = [c for c in features if c in df.columns]
    df[float_cols] = df[float_cols].astype(float)

    # lag 特徵
    for col in lag_cols:
        for lag in lag_days:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    # 籌碼累積
    for col in roll_cols:
        for w_r in roll_windows:
            df[f'{col}_cum{w_r}'] = (
                df[col].shift(1).rolling(w_r, min_periods=max(1, w_r // 2)).sum()
            )

    # sector momentum
    if sector_rows:
        sec = pd.DataFrame([dict(r) for r in sector_rows])
        sec['date'] = pd.to_datetime(sec['date'])
        sec['close'] = sec['close'].astype(float)
        sec = sec.sort_values(['stock_code', 'date'])
        sec['r1'] = sec.groupby('stock_code')['close'].pct_change(1)
        sec['r5'] = sec.groupby('stock_code')['close'].pct_change(5)
        avg = sec.groupby('date')[['r1', 'r5']].mean().reset_index()
        avg.columns = ['date', 'sector_return_1d', 'sector_return_5d']
        df = df.merge(avg, on='date', how='left')
    else:
        df['sector_return_1d'] = 0.0
        df['sector_return_5d'] = 0.0

    last = df.iloc[[-1]].copy()

    # 補 0 給仍缺的特徵
    for f in features:
        if f not in last.columns or last[f].isna().any():
            last[f] = 0.0

    # PostgreSQL NUMERIC 欄位會是 decimal.Decimal，統一轉 float
    for col in scaler_stats:
        if col in last.columns:
            last[col] = last[col].astype(float) / scaler_stats[col]

    X        = last[features].astype(float).values
    lgbm_p   = float(lgbm_model.predict_proba(X)[0][1])
    xgb_p    = float(xgb_model.predict_proba(X)[0][1])
    prob     = w * lgbm_p + (1 - w) * xgb_p
    score    = round(prob * 100, 1)
    return {
        'stock_code':  stock_code,
        'date':        str(df['date'].iloc[-1].date()),
        'probability': round(prob, 4),
        'score':       score,
        'signal':      _prob_to_signal(prob),
        'lgbm_prob':   round(lgbm_p, 4),
        'xgb_prob':    round(xgb_p, 4),
    }


def _predict_stock_v3(stock_code: str, target_date: str = None) -> dict:
    """v3 模型預測：三模型融合 + Platt Scaling 校正"""
    artifact     = _load_artifact(3)
    lgbm_model   = artifact['lgbm_model']
    xgb_model    = artifact['xgb_model']
    cat_model    = artifact['cat_model']
    calibrator   = artifact['calibrator']
    scaler_stats = artifact['scaler_stats']
    features     = artifact['features']
    lag_cols     = artifact['lag_cols']
    lag_days     = artifact['lag_days']
    roll_cols    = artifact['roll_cols']
    roll_windows = artifact['roll_windows']
    bw           = artifact['blend_weights']   # (lgbm_w, xgb_w, cat_w)

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            date_filter = 'AND ti.date <= %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            cur.execute(f"""
                SELECT s.industry, ti.date,
                    dp.open, dp.high, dp.low, dp.close,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14, ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = ti.stock_id AND dp.date = ti.date
                WHERE s.stock_code = %s {date_filter}
                ORDER BY ti.date DESC LIMIT 25
            """, params)
            rows = cur.fetchall()
        if not rows:
            raise ValueError(f'找不到 {stock_code} 的資料')

        industry = rows[0]['industry']

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s2.stock_code, dp.date, dp.close
                FROM daily_prices dp
                JOIN stocks s2 ON s2.id = dp.stock_id
                WHERE s2.industry = %s
                  AND dp.date >= (
                      SELECT date FROM daily_prices dp2
                      JOIN stocks s3 ON s3.id = dp2.stock_id
                      WHERE s3.stock_code = %s
                      ORDER BY dp2.date DESC LIMIT 1 OFFSET 9
                  )
                ORDER BY s2.stock_code, dp.date
            """, [industry, stock_code])
            sector_rows = cur.fetchall()
    finally:
        conn.close()

    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df['date'] = pd.to_datetime(df['date'])
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)

    # lag 特徵
    for col in lag_cols:
        for lag in lag_days:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    # 籌碼累積
    for col in roll_cols:
        for w_r in roll_windows:
            df[f'{col}_cum{w_r}'] = (
                df[col].shift(1).rolling(w_r, min_periods=max(1, w_r // 2)).sum()
            )

    # sector momentum
    if sector_rows:
        sec = pd.DataFrame([dict(r) for r in sector_rows])
        sec['date'] = pd.to_datetime(sec['date'])
        sec['close'] = sec['close'].astype(float)
        sec = sec.sort_values(['stock_code', 'date'])
        sec['r1'] = sec.groupby('stock_code')['close'].pct_change(1)
        sec['r5'] = sec.groupby('stock_code')['close'].pct_change(5)
        avg = sec.groupby('date')[['r1', 'r5']].mean().reset_index()
        avg.columns = ['date', 'sector_return_1d', 'sector_return_5d']
        df = df.merge(avg, on='date', how='left')
    else:
        df['sector_return_1d'] = 0.0
        df['sector_return_5d'] = 0.0

    # v3 price pattern features
    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl
    df['hl_ratio']       = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)
    prev_close           = df['close'].shift(1)
    df['gap']            = (df['open'] - prev_close) / prev_close.clip(lower=1e-8)
    ret1d                = df['close'].pct_change(1)
    ret5d                = df['close'].pct_change(5)
    is_up                = (ret1d > 0).astype(float)
    df['up_days_5']      = is_up.shift(1).rolling(5,  min_periods=3).sum()
    df['up_days_10']     = is_up.shift(1).rolling(10, min_periods=5).sum()
    df['rs_1d']          = ret1d - df['sector_return_1d']
    df['rs_5d']          = ret5d - df['sector_return_5d']

    last = df.iloc[[-1]].copy()

    for f in features:
        if f not in last.columns or last[f].isna().any():
            last[f] = 0.0

    # PostgreSQL NUMERIC 欄位會是 decimal.Decimal，統一轉 float
    for col in scaler_stats:
        if col in last.columns:
            last[col] = last[col].astype(float) / scaler_stats[col]

    # 使用 numpy array 避免 DataFrame 欄位名稱與訓練時不符導致特徵錯位
    X       = last[features].astype(float).values
    lgbm_p  = float(lgbm_model.predict_proba(X)[0][1])
    xgb_p   = float(xgb_model.predict_proba(X)[0][1])
    cat_p   = float(cat_model.predict_proba(X)[0][1])
    raw     = bw[0] * lgbm_p + bw[1] * xgb_p + bw[2] * cat_p
    prob    = float(calibrator.predict_proba([[raw]])[0][1])
    score   = round(prob * 100, 1)
    return {
        'stock_code':  stock_code,
        'date':        str(df['date'].iloc[-1].date()),
        'probability': round(prob, 4),
        'score':       score,
        'signal':      _prob_to_signal(prob),
        'lgbm_prob':   round(lgbm_p, 4),
        'xgb_prob':    round(xgb_p, 4),
        'cat_prob':    round(cat_p, 4),
        'raw_blend':   round(raw, 4),
    }


def _predict_stock_v4(stock_code: str, target_date: str = None) -> dict:
    """v4 模型預測：三模型融合 + Platt Scaling + 6 個新資料源特徵"""
    artifact     = _load_artifact(4)
    lgbm_model   = artifact['lgbm_model']
    xgb_model    = artifact['xgb_model']
    cat_model    = artifact['cat_model']
    calibrator   = artifact['calibrator']
    scaler_stats = artifact['scaler_stats']
    features     = artifact['features']
    lag_cols     = artifact['lag_cols']
    lag_days     = artifact['lag_days']
    roll_cols    = artifact['roll_cols']
    roll_windows = artifact['roll_windows']
    bw           = artifact['blend_weights']

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            date_filter = 'AND ti.date <= %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            cur.execute(f"""
                SELECT s.industry, ti.date,
                    dp.open, dp.high, dp.low, dp.close,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14, ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net,
                    mr.revenue_yoy::float             AS revenue_yoy,
                    mr3.revenue_yoy_3m_avg::float     AS revenue_yoy_3m_avg,
                    mi.futures_oi_net::float          AS futures_oi_net,
                    ns.news_sentiment::float          AS news_sentiment,
                    ss.shareholder_chg_pct::float     AS shareholder_chg_pct
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = ti.stock_id AND dp.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT yoy_pct::float AS revenue_yoy
                    FROM monthly_revenue
                    WHERE stock_id = ti.stock_id
                      AND (year * 100 + month) <
                          EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                    ORDER BY year DESC, month DESC
                    LIMIT 1
                ) mr ON TRUE
                LEFT JOIN LATERAL (
                    SELECT AVG(yoy_pct)::float AS revenue_yoy_3m_avg
                    FROM (
                        SELECT yoy_pct
                        FROM monthly_revenue
                        WHERE stock_id = ti.stock_id
                          AND (year * 100 + month) <
                              EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                        ORDER BY year DESC, month DESC
                        LIMIT 3
                    ) sub3
                ) mr3 ON TRUE
                LEFT JOIN market_indicators mi ON mi.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT AVG(sentiment_score)::float AS news_sentiment
                    FROM news_sentiment ns_inner
                    WHERE ns_inner.stock_id = ti.stock_id
                      AND ns_inner.date BETWEEN ti.date - INTERVAL '6 days' AND ti.date - INTERVAL '1 day'
                ) ns ON TRUE
                LEFT JOIN LATERAL (
                    SELECT change_pct::float AS shareholder_chg_pct
                    FROM shareholder_stats
                    WHERE stock_id = ti.stock_id
                      AND date <= ti.date
                    ORDER BY date DESC
                    LIMIT 1
                ) ss ON TRUE
                WHERE s.stock_code = %s {date_filter}
                ORDER BY ti.date DESC LIMIT 25
            """, params)
            rows = cur.fetchall()
        if not rows:
            raise ValueError(f'找不到 {stock_code} 的資料')

        industry = rows[0]['industry']

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s2.stock_code, dp.date, dp.close
                FROM daily_prices dp
                JOIN stocks s2 ON s2.id = dp.stock_id
                WHERE s2.industry = %s
                  AND dp.date >= (
                      SELECT date FROM daily_prices dp2
                      JOIN stocks s3 ON s3.id = dp2.stock_id
                      WHERE s3.stock_code = %s
                      ORDER BY dp2.date DESC LIMIT 1 OFFSET 9
                  )
                ORDER BY s2.stock_code, dp.date
            """, [industry, stock_code])
            sector_rows = cur.fetchall()
    finally:
        conn.close()

    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df['date'] = pd.to_datetime(df['date'])
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)

    # v4 缺失值語意：None(NULL) → NaN，建立 is_missing 旗標，再 forward-fill
    for col in ['revenue_yoy', 'revenue_yoy_3m_avg', 'futures_oi_net',
                'news_sentiment', 'shareholder_chg_pct']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['revenue_yoy_missing']         = df['revenue_yoy'].isna().astype(float)
    df['revenue_yoy']                  = df['revenue_yoy'].ffill()
    df['revenue_yoy_3m_avg']           = df['revenue_yoy_3m_avg'].ffill()

    df['futures_oi_missing']           = df['futures_oi_net'].isna().astype(float)
    df['futures_oi_net']               = df['futures_oi_net'].ffill().fillna(0.0)

    df['news_sentiment_missing']       = df['news_sentiment'].isna().astype(float)
    df['news_sentiment']               = df['news_sentiment'].ffill(limit=5)

    df['shareholder_chg_pct_missing']  = df['shareholder_chg_pct'].isna().astype(float)
    df['shareholder_chg_pct']          = df['shareholder_chg_pct'].ffill(limit=7)

    # lag 特徵
    for col in lag_cols:
        for lag in lag_days:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    # 籌碼累積
    for col in roll_cols:
        for w_r in roll_windows:
            df[f'{col}_cum{w_r}'] = (
                df[col].shift(1).rolling(w_r, min_periods=max(1, w_r // 2)).sum()
            )

    # sector momentum
    if sector_rows:
        sec = pd.DataFrame([dict(r) for r in sector_rows])
        sec['date'] = pd.to_datetime(sec['date'])
        sec['close'] = sec['close'].astype(float)
        sec = sec.sort_values(['stock_code', 'date'])
        sec['r1'] = sec.groupby('stock_code')['close'].pct_change(1)
        sec['r5'] = sec.groupby('stock_code')['close'].pct_change(5)
        avg = sec.groupby('date')[['r1', 'r5']].mean().reset_index()
        avg.columns = ['date', 'sector_return_1d', 'sector_return_5d']
        df = df.merge(avg, on='date', how='left')
    else:
        df['sector_return_1d'] = 0.0
        df['sector_return_5d'] = 0.0

    # v3 price pattern features
    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl
    df['hl_ratio']       = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)
    prev_close           = df['close'].shift(1)
    df['gap']            = (df['open'] - prev_close) / prev_close.clip(lower=1e-8)
    ret1d                = df['close'].pct_change(1)
    ret5d                = df['close'].pct_change(5)
    is_up                = (ret1d > 0).astype(float)
    df['up_days_5']      = is_up.shift(1).rolling(5,  min_periods=3).sum()
    df['up_days_10']     = is_up.shift(1).rolling(10, min_periods=5).sum()
    df['rs_1d']          = ret1d - df['sector_return_1d']
    df['rs_5d']          = ret5d - df['sector_return_5d']

    # v4 futures_oi_net_chg5（在 25 筆窗口內計算，ffill 已完成）
    df['futures_oi_net_chg5'] = df['futures_oi_net'].diff(5).fillna(0.0)

    last = df.iloc[[-1]].copy()

    for f in features:
        if f not in last.columns or last[f].isna().any():
            last[f] = 0.0

    for col in scaler_stats:
        if col in last.columns:
            last[col] = last[col].astype(float) / scaler_stats[col]

    X       = last[features].astype(float).values
    lgbm_p  = float(lgbm_model.predict_proba(X)[0][1])
    xgb_p   = float(xgb_model.predict_proba(X)[0][1])
    cat_p   = float(cat_model.predict_proba(X)[0][1])
    raw     = bw[0] * lgbm_p + bw[1] * xgb_p + bw[2] * cat_p
    prob    = float(calibrator.predict_proba([[raw]])[0][1])
    score   = round(prob * 100, 1)
    return {
        'stock_code':  stock_code,
        'date':        str(df['date'].iloc[-1].date()),
        'probability': round(prob, 4),
        'score':       score,
        'signal':      _prob_to_signal(prob),
        'lgbm_prob':   round(lgbm_p, 4),
        'xgb_prob':    round(xgb_p, 4),
        'cat_prob':    round(cat_p, 4),
        'raw_blend':   round(raw, 4),
    }


def _predict_stock_v5(stock_code: str, target_date: str = None) -> dict:
    """v5 模型預測：動態混合權重 + Platt Scaling + 特徵漂移偵測"""
    artifact     = _load_artifact(5)
    lgbm_model   = artifact['lgbm_model']
    xgb_model    = artifact['xgb_model']
    cat_model    = artifact['cat_model']
    calibrator   = artifact['calibrator']
    scaler_stats = artifact['scaler_stats']
    features     = artifact['features']
    lag_cols     = artifact['lag_cols']
    lag_days     = artifact['lag_days']
    roll_cols    = artifact['roll_cols']
    roll_windows = artifact['roll_windows']
    bw           = artifact['blend_weights']   # 動態計算的 (w_lgb, w_xgb, w_cat)
    feature_stats = artifact.get('feature_stats', {})

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            date_filter = 'AND ti.date <= %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            cur.execute(f"""
                SELECT s.industry, ti.date,
                    dp.open, dp.high, dp.low, dp.close,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14, ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net,
                    mr.revenue_yoy::float             AS revenue_yoy,
                    mr3.revenue_yoy_3m_avg::float     AS revenue_yoy_3m_avg,
                    mi.futures_oi_net::float          AS futures_oi_net,
                    ns.news_sentiment::float          AS news_sentiment,
                    ss.shareholder_chg_pct::float     AS shareholder_chg_pct
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = ti.stock_id AND dp.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT yoy_pct::float AS revenue_yoy
                    FROM monthly_revenue
                    WHERE stock_id = ti.stock_id
                      AND (year * 100 + month) <
                          EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                    ORDER BY year DESC, month DESC
                    LIMIT 1
                ) mr ON TRUE
                LEFT JOIN LATERAL (
                    SELECT AVG(yoy_pct)::float AS revenue_yoy_3m_avg
                    FROM (
                        SELECT yoy_pct
                        FROM monthly_revenue
                        WHERE stock_id = ti.stock_id
                          AND (year * 100 + month) <
                              EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                        ORDER BY year DESC, month DESC
                        LIMIT 3
                    ) sub3
                ) mr3 ON TRUE
                LEFT JOIN market_indicators mi ON mi.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT AVG(sentiment_score)::float AS news_sentiment
                    FROM news_sentiment ns_inner
                    WHERE ns_inner.stock_id = ti.stock_id
                      AND ns_inner.date BETWEEN ti.date - INTERVAL '6 days' AND ti.date - INTERVAL '1 day'
                ) ns ON TRUE
                LEFT JOIN LATERAL (
                    SELECT change_pct::float AS shareholder_chg_pct
                    FROM shareholder_stats
                    WHERE stock_id = ti.stock_id
                      AND date <= ti.date
                    ORDER BY date DESC
                    LIMIT 1
                ) ss ON TRUE
                WHERE s.stock_code = %s {date_filter}
                ORDER BY ti.date DESC LIMIT 25
            """, params)
            rows = cur.fetchall()
        if not rows:
            raise ValueError(f'找不到 {stock_code} 的資料')

        industry = rows[0]['industry']

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s2.stock_code, dp.date, dp.close
                FROM daily_prices dp
                JOIN stocks s2 ON s2.id = dp.stock_id
                WHERE s2.industry = %s
                  AND dp.date >= (
                      SELECT date FROM daily_prices dp2
                      JOIN stocks s3 ON s3.id = dp2.stock_id
                      WHERE s3.stock_code = %s
                      ORDER BY dp2.date DESC LIMIT 1 OFFSET 9
                  )
                ORDER BY s2.stock_code, dp.date
            """, [industry, stock_code])
            sector_rows = cur.fetchall()
    finally:
        conn.close()

    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df['date'] = pd.to_datetime(df['date'])
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)

    # 缺失值語意：None(NULL) → NaN，建立 is_missing 旗標，再 forward-fill
    for col in ['revenue_yoy', 'revenue_yoy_3m_avg', 'futures_oi_net',
                'news_sentiment', 'shareholder_chg_pct']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['revenue_yoy_missing']         = df['revenue_yoy'].isna().astype(float)
    df['revenue_yoy']                  = df['revenue_yoy'].ffill()
    df['revenue_yoy_3m_avg']           = df['revenue_yoy_3m_avg'].ffill()

    df['futures_oi_missing']           = df['futures_oi_net'].isna().astype(float)
    df['futures_oi_net']               = df['futures_oi_net'].ffill().fillna(0.0)

    df['news_sentiment_missing']       = df['news_sentiment'].isna().astype(float)
    df['news_sentiment']               = df['news_sentiment'].ffill(limit=5)

    df['shareholder_chg_pct_missing']  = df['shareholder_chg_pct'].isna().astype(float)
    df['shareholder_chg_pct']          = df['shareholder_chg_pct'].ffill(limit=7)

    # lag 特徵
    for col in lag_cols:
        for lag in lag_days:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    # 籌碼累積
    for col in roll_cols:
        for w_r in roll_windows:
            df[f'{col}_cum{w_r}'] = (
                df[col].shift(1).rolling(w_r, min_periods=max(1, w_r // 2)).sum()
            )

    # sector momentum
    if sector_rows:
        sec = pd.DataFrame([dict(r) for r in sector_rows])
        sec['date'] = pd.to_datetime(sec['date'])
        sec['close'] = sec['close'].astype(float)
        sec = sec.sort_values(['stock_code', 'date'])
        sec['r1'] = sec.groupby('stock_code')['close'].pct_change(1)
        sec['r5'] = sec.groupby('stock_code')['close'].pct_change(5)
        avg = sec.groupby('date')[['r1', 'r5']].mean().reset_index()
        avg.columns = ['date', 'sector_return_1d', 'sector_return_5d']
        df = df.merge(avg, on='date', how='left')
    else:
        df['sector_return_1d'] = 0.0
        df['sector_return_5d'] = 0.0

    # price pattern features
    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl
    df['hl_ratio']       = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)
    prev_close           = df['close'].shift(1)
    df['gap']            = (df['open'] - prev_close) / prev_close.clip(lower=1e-8)
    ret1d                = df['close'].pct_change(1)
    ret5d                = df['close'].pct_change(5)
    is_up                = (ret1d > 0).astype(float)
    df['up_days_5']      = is_up.shift(1).rolling(5,  min_periods=3).sum()
    df['up_days_10']     = is_up.shift(1).rolling(10, min_periods=5).sum()
    df['rs_1d']          = ret1d - df['sector_return_1d']
    df['rs_5d']          = ret5d - df['sector_return_5d']

    df['futures_oi_net_chg5'] = df['futures_oi_net'].diff(5).fillna(0.0)

    last = df.iloc[[-1]].copy()

    for f in features:
        if f not in last.columns or last[f].isna().any():
            last[f] = 0.0

    for col in scaler_stats:
        if col in last.columns:
            last[col] = last[col].astype(float) / scaler_stats[col]

    # 特徵漂移偵測（只在有足夠歷史資料時執行）
    drift_info = None
    if feature_stats and len(df) >= 10:
        try:
            from ml.drift import check_feature_drift
            drift_info = check_feature_drift(df, feature_stats)
            if drift_info['has_drift']:
                logger.warning(
                    f'[v5 drift] {stock_code}: {drift_info["summary"]}'
                )
        except Exception as e:
            logger.debug(f'[v5 drift] 漂移偵測略過：{e}')

    X       = last[features].astype(float).values
    lgbm_p  = float(lgbm_model.predict_proba(X)[0][1])
    xgb_p   = float(xgb_model.predict_proba(X)[0][1])
    cat_p   = float(cat_model.predict_proba(X)[0][1])
    raw     = bw[0] * lgbm_p + bw[1] * xgb_p + bw[2] * cat_p
    prob    = float(calibrator.predict_proba([[raw]])[0][1])
    score   = round(prob * 100, 1)

    result = {
        'stock_code':   stock_code,
        'date':         str(df['date'].iloc[-1].date()),
        'probability':  round(prob, 4),
        'score':        score,
        'signal':       _prob_to_signal(prob),
        'lgbm_prob':    round(lgbm_p, 4),
        'xgb_prob':     round(xgb_p, 4),
        'cat_prob':     round(cat_p, 4),
        'raw_blend':    round(raw, 4),
        'blend_weights': {'lgbm': round(bw[0], 3), 'xgb': round(bw[1], 3), 'cat': round(bw[2], 3)},
    }
    if drift_info is not None:
        result['drift'] = {
            'has_drift': drift_info['has_drift'],
            'summary':   drift_info['summary'],
        }
    return result


def _streak_positive(series: pd.Series) -> pd.Series:
    """回傳每個位置連續正值（>0）的累計天數，遇非正值重置為 0。"""
    is_pos = (series > 0).astype(int)
    reset_group = (~(series > 0)).cumsum()
    return is_pos.groupby(reset_group).cumsum().astype(float)


def _predict_stock_v6(stock_code: str, target_date: str = None) -> dict:
    """v6 模型預測：v5 基礎上新增 52 週高低位置 + 連續買超天數（需 270 筆歷史）"""
    artifact      = _load_artifact(6)
    lgbm_model    = artifact['lgbm_model']
    xgb_model     = artifact['xgb_model']
    cat_model     = artifact['cat_model']
    calibrator    = artifact['calibrator']
    scaler_stats  = artifact['scaler_stats']
    features      = artifact['features']
    lag_cols      = artifact['lag_cols']
    lag_days      = artifact['lag_days']
    roll_cols     = artifact['roll_cols']
    roll_windows  = artifact['roll_windows']
    bw            = artifact['blend_weights']
    feature_stats = artifact.get('feature_stats', {})
    weeks_52      = artifact.get('weeks_52', 252)
    weeks_52_min  = artifact.get('weeks_52_min', 63)

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            date_filter = 'AND ti.date <= %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            # v6 需要 270 筆（52 週 252 + 緩衝）才能計算 52 週滾動特徵
            cur.execute(f"""
                SELECT s.industry, ti.date,
                    dp.open, dp.high, dp.low, dp.close,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14, ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net,
                    mr.revenue_yoy::float             AS revenue_yoy,
                    mr3.revenue_yoy_3m_avg::float     AS revenue_yoy_3m_avg,
                    mi.futures_oi_net::float          AS futures_oi_net,
                    ns.news_sentiment::float          AS news_sentiment,
                    ss.shareholder_chg_pct::float     AS shareholder_chg_pct
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = ti.stock_id AND dp.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT yoy_pct::float AS revenue_yoy
                    FROM monthly_revenue
                    WHERE stock_id = ti.stock_id
                      AND (year * 100 + month) <
                          EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                    ORDER BY year DESC, month DESC
                    LIMIT 1
                ) mr ON TRUE
                LEFT JOIN LATERAL (
                    SELECT AVG(yoy_pct)::float AS revenue_yoy_3m_avg
                    FROM (
                        SELECT yoy_pct
                        FROM monthly_revenue
                        WHERE stock_id = ti.stock_id
                          AND (year * 100 + month) <
                              EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                        ORDER BY year DESC, month DESC
                        LIMIT 3
                    ) sub3
                ) mr3 ON TRUE
                LEFT JOIN market_indicators mi ON mi.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT AVG(sentiment_score)::float AS news_sentiment
                    FROM news_sentiment ns_inner
                    WHERE ns_inner.stock_id = ti.stock_id
                      AND ns_inner.date BETWEEN ti.date - INTERVAL '6 days' AND ti.date - INTERVAL '1 day'
                ) ns ON TRUE
                LEFT JOIN LATERAL (
                    SELECT change_pct::float AS shareholder_chg_pct
                    FROM shareholder_stats
                    WHERE stock_id = ti.stock_id
                      AND date <= ti.date
                    ORDER BY date DESC
                    LIMIT 1
                ) ss ON TRUE
                WHERE s.stock_code = %s {date_filter}
                ORDER BY ti.date DESC LIMIT 270
            """, params)
            rows = cur.fetchall()
        if not rows:
            raise ValueError(f'找不到 {stock_code} 的資料')

        industry = rows[0]['industry']

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s2.stock_code, dp.date, dp.close
                FROM daily_prices dp
                JOIN stocks s2 ON s2.id = dp.stock_id
                WHERE s2.industry = %s
                  AND dp.date >= (
                      SELECT date FROM daily_prices dp2
                      JOIN stocks s3 ON s3.id = dp2.stock_id
                      WHERE s3.stock_code = %s
                      ORDER BY dp2.date DESC LIMIT 1 OFFSET 9
                  )
                ORDER BY s2.stock_code, dp.date
            """, [industry, stock_code])
            sector_rows = cur.fetchall()
    finally:
        conn.close()

    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df['date'] = pd.to_datetime(df['date'])
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)

    # v4 缺失值語意
    for col in ['revenue_yoy', 'revenue_yoy_3m_avg', 'futures_oi_net',
                'news_sentiment', 'shareholder_chg_pct']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['revenue_yoy_missing']        = df['revenue_yoy'].isna().astype(float)
    df['revenue_yoy']                 = df['revenue_yoy'].ffill()
    df['revenue_yoy_3m_avg']          = df['revenue_yoy_3m_avg'].ffill()

    df['futures_oi_missing']          = df['futures_oi_net'].isna().astype(float)
    df['futures_oi_net']              = df['futures_oi_net'].ffill().fillna(0.0)

    df['news_sentiment_missing']      = df['news_sentiment'].isna().astype(float)
    df['news_sentiment']              = df['news_sentiment'].ffill(limit=5)

    df['shareholder_chg_pct_missing'] = df['shareholder_chg_pct'].isna().astype(float)
    df['shareholder_chg_pct']         = df['shareholder_chg_pct'].ffill(limit=7)

    # lag 特徵
    for col in lag_cols:
        for lag in lag_days:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    # 籌碼累積
    for col in roll_cols:
        for w_r in roll_windows:
            df[f'{col}_cum{w_r}'] = (
                df[col].shift(1).rolling(w_r, min_periods=max(1, w_r // 2)).sum()
            )

    # sector momentum
    if sector_rows:
        sec = pd.DataFrame([dict(r) for r in sector_rows])
        sec['date'] = pd.to_datetime(sec['date'])
        sec['close'] = sec['close'].astype(float)
        sec = sec.sort_values(['stock_code', 'date'])
        sec['r1'] = sec.groupby('stock_code')['close'].pct_change(1)
        sec['r5'] = sec.groupby('stock_code')['close'].pct_change(5)
        avg = sec.groupby('date')[['r1', 'r5']].mean().reset_index()
        avg.columns = ['date', 'sector_return_1d', 'sector_return_5d']
        df = df.merge(avg, on='date', how='left')
    else:
        df['sector_return_1d'] = 0.0
        df['sector_return_5d'] = 0.0

    # price pattern features
    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl
    df['hl_ratio']       = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)
    prev_close           = df['close'].shift(1)
    df['gap']            = (df['open'] - prev_close) / prev_close.clip(lower=1e-8)
    ret1d                = df['close'].pct_change(1)
    ret5d                = df['close'].pct_change(5)
    is_up                = (ret1d > 0).astype(float)
    df['up_days_5']      = is_up.shift(1).rolling(5,  min_periods=3).sum()
    df['up_days_10']     = is_up.shift(1).rolling(10, min_periods=5).sum()
    df['rs_1d']          = ret1d - df['sector_return_1d']
    df['rs_5d']          = ret5d - df['sector_return_5d']

    df['futures_oi_net_chg5'] = df['futures_oi_net'].diff(5).fillna(0.0)

    # v6：52 週高低位置（shift(1) 避免 look-ahead）
    high_52w = df['high'].shift(1).rolling(weeks_52, min_periods=weeks_52_min).max()
    low_52w  = df['low'].shift(1).rolling(weeks_52, min_periods=weeks_52_min).min()
    _range   = (high_52w - low_52w).clip(lower=1e-8)
    df['pos_52w']        = ((df['close'] - low_52w) / _range).fillna(0.0)
    df['high_52w_ratio'] = (df['close'] / high_52w.clip(lower=1e-8)).fillna(0.0)

    # v6：連續買超天數（shift(1) 避免 look-ahead）
    df['trust_net_streak']   = _streak_positive(df['trust_net'].shift(1).fillna(0))
    df['foreign_net_streak'] = _streak_positive(df['foreign_net'].shift(1).fillna(0))

    last = df.iloc[[-1]].copy()

    for f in features:
        if f not in last.columns or last[f].isna().any():
            last[f] = 0.0

    for col in scaler_stats:
        if col in last.columns:
            last[col] = last[col].astype(float) / scaler_stats[col]

    # 特徵漂移偵測
    drift_info = None
    if feature_stats and len(df) >= 10:
        try:
            from ml.drift import check_feature_drift
            from notify.line_notify import push_text as _push_text

            def _drift_alert(msg: str):
                _push_text(f'{msg}\n股票：{stock_code}')

            drift_info = check_feature_drift(df, feature_stats, alert_fn=_drift_alert)
            if drift_info['has_drift']:
                logger.warning(f'[v6 drift] {stock_code}: {drift_info["summary"]}')
        except Exception as e:
            logger.debug(f'[v6 drift] 漂移偵測略過：{e}')

    X      = last[features].astype(float).values
    lgbm_p = float(lgbm_model.predict_proba(X)[0][1])
    xgb_p  = float(xgb_model.predict_proba(X)[0][1])
    cat_p  = float(cat_model.predict_proba(X)[0][1])
    raw    = bw[0] * lgbm_p + bw[1] * xgb_p + bw[2] * cat_p
    prob   = float(calibrator.predict_proba([[raw]])[0][1])
    score  = round(prob * 100, 1)

    # 資料品質檢查：歷史資料不足時 52 週特徵填 0 無效
    history_len  = len(df)
    v6_data_ok   = history_len >= weeks_52_min
    v6_dq_warning = (
        None if v6_data_ok
        else f'歷史資料僅 {history_len} 筆（需 ≥ {weeks_52_min}），52週特徵無效'
    )
    if v6_dq_warning:
        logger.warning(f'[v6 dq] {stock_code}: {v6_dq_warning}')

    result = {
        'stock_code':    stock_code,
        'date':          str(df['date'].iloc[-1].date()),
        'probability':   round(prob, 4),
        'score':         score,
        'signal':        _prob_to_signal(prob),
        'lgbm_prob':     round(lgbm_p, 4),
        'xgb_prob':      round(xgb_p, 4),
        'cat_prob':      round(cat_p, 4),
        'raw_blend':     round(raw, 4),
        'blend_weights': {'lgbm': round(bw[0], 3), 'xgb': round(bw[1], 3), 'cat': round(bw[2], 3)},
        'v6_features':   {
            'pos_52w':            round(float(last['pos_52w'].iloc[0]), 4),
            'high_52w_ratio':     round(float(last['high_52w_ratio'].iloc[0]), 4),
            'trust_net_streak':   int(last['trust_net_streak'].iloc[0]),
            'foreign_net_streak': int(last['foreign_net_streak'].iloc[0]),
            'data_quality': {
                'ok':           v6_data_ok,
                'history_days': history_len,
                'warning':      v6_dq_warning,
            },
        },
    }
    if drift_info is not None:
        result['drift'] = {
            'has_drift': drift_info['has_drift'],
            'summary':   drift_info['summary'],
        }
    return result


def _predict_stock_v7(stock_code: str, target_date: str = None) -> dict:
    """v7 模型預測：v6 基礎上新增 FinBERT NLP 情緒特徵（69 個特徵）"""
    artifact      = _load_artifact(7)
    lgbm_model    = artifact['lgbm_model']
    xgb_model     = artifact['xgb_model']
    cat_model     = artifact['cat_model']
    calibrator    = artifact['calibrator']
    scaler_stats  = artifact['scaler_stats']
    features      = artifact['features']
    lag_cols      = artifact['lag_cols']
    lag_days      = artifact['lag_days']
    roll_cols     = artifact['roll_cols']
    roll_windows  = artifact['roll_windows']
    bw            = artifact['blend_weights']
    feature_stats = artifact.get('feature_stats', {})
    weeks_52      = artifact.get('weeks_52', 252)
    weeks_52_min  = artifact.get('weeks_52_min', 63)

    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            date_filter = 'AND ti.date <= %s' if target_date else ''
            params = [stock_code, target_date] if target_date else [stock_code]
            cur.execute(f"""
                SELECT s.industry, ti.date,
                    dp.open, dp.high, dp.low, dp.close,
                    ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                    ti.rsi14, ti.macd, ti.macd_signal, ti.macd_hist,
                    ti.bb_width, ti.bb_position,
                    ti.k_value, ti.d_value, ti.kd_diff,
                    ti.volume_ratio, ti.atr14,
                    COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                    COALESCE(ii.trust_net,   0)::float AS trust_net,
                    COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                    COALESCE(ii.total_net,   0)::float AS total_net,
                    mr.revenue_yoy::float             AS revenue_yoy,
                    mr3.revenue_yoy_3m_avg::float     AS revenue_yoy_3m_avg,
                    mi.futures_oi_net::float          AS futures_oi_net,
                    ns.news_sentiment::float          AS news_sentiment,
                    ss.shareholder_chg_pct::float     AS shareholder_chg_pct,
                    fb.finbert_score::float           AS finbert_score,
                    fb.finbert_score_3d::float        AS finbert_score_3d,
                    fb.finbert_pos::float             AS finbert_pos,
                    fb.news_vol_3d::float             AS news_vol_3d
                FROM technical_indicators ti
                JOIN stocks s ON s.id = ti.stock_id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = ti.stock_id AND ii.date = ti.date
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = ti.stock_id AND dp.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT yoy_pct::float AS revenue_yoy
                    FROM monthly_revenue
                    WHERE stock_id = ti.stock_id
                      AND (year * 100 + month) <
                          EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                    ORDER BY year DESC, month DESC LIMIT 1
                ) mr ON TRUE
                LEFT JOIN LATERAL (
                    SELECT AVG(yoy_pct)::float AS revenue_yoy_3m_avg
                    FROM (
                        SELECT yoy_pct FROM monthly_revenue
                        WHERE stock_id = ti.stock_id
                          AND (year * 100 + month) <
                              EXTRACT(YEAR FROM ti.date)::int * 100 + EXTRACT(MONTH FROM ti.date)::int
                        ORDER BY year DESC, month DESC LIMIT 3
                    ) sub3
                ) mr3 ON TRUE
                LEFT JOIN market_indicators mi ON mi.date = ti.date
                LEFT JOIN LATERAL (
                    SELECT AVG(sentiment_score)::float AS news_sentiment
                    FROM news_sentiment ns_inner
                    WHERE ns_inner.stock_id = ti.stock_id
                      AND ns_inner.date BETWEEN ti.date - INTERVAL '6 days'
                                           AND ti.date - INTERVAL '1 day'
                ) ns ON TRUE
                LEFT JOIN LATERAL (
                    SELECT change_pct::float AS shareholder_chg_pct
                    FROM shareholder_stats
                    WHERE stock_id = ti.stock_id AND date <= ti.date
                    ORDER BY date DESC LIMIT 1
                ) ss ON TRUE
                LEFT JOIN LATERAL (
                    SELECT
                        AVG(fb_inner.finbert_score)::float AS finbert_score,
                        AVG(CASE WHEN fb_inner.date >= ti.date - INTERVAL '2 days'
                            THEN fb_inner.finbert_score END)::float AS finbert_score_3d,
                        AVG(fb_inner.finbert_positive)::float AS finbert_pos,
                        COALESCE(SUM(
                            CASE WHEN fb_inner.date >= ti.date - INTERVAL '2 days'
                            THEN fb_inner.article_count END
                        ), 0)::float AS news_vol_3d
                    FROM news_sentiment fb_inner
                    WHERE fb_inner.stock_id = ti.stock_id
                      AND fb_inner.finbert_score IS NOT NULL
                      AND fb_inner.date BETWEEN ti.date - INTERVAL '6 days'
                                           AND ti.date - INTERVAL '1 day'
                ) fb ON TRUE
                WHERE s.stock_code = %s {date_filter}
                ORDER BY ti.date DESC LIMIT 270
            """, params)
            rows = cur.fetchall()
        if not rows:
            raise ValueError(f'找不到 {stock_code} 的資料')

        industry = rows[0]['industry']

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s2.stock_code, dp.date, dp.close
                FROM daily_prices dp
                JOIN stocks s2 ON s2.id = dp.stock_id
                WHERE s2.industry = %s
                  AND dp.date >= (
                      SELECT date FROM daily_prices dp2
                      JOIN stocks s3 ON s3.id = dp2.stock_id
                      WHERE s3.stock_code = %s
                      ORDER BY dp2.date DESC LIMIT 1 OFFSET 9
                  )
                ORDER BY s2.stock_code, dp.date
            """, [industry, stock_code])
            sector_rows = cur.fetchall()
    finally:
        conn.close()

    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df['date'] = pd.to_datetime(df['date'])
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)

    # v4 缺失值語意
    for col in ['revenue_yoy', 'revenue_yoy_3m_avg', 'futures_oi_net',
                'news_sentiment', 'shareholder_chg_pct',
                'finbert_score', 'finbert_score_3d', 'finbert_pos', 'news_vol_3d']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['revenue_yoy_missing']        = df['revenue_yoy'].isna().astype(float)
    df['revenue_yoy']                 = df['revenue_yoy'].ffill()
    df['revenue_yoy_3m_avg']          = df['revenue_yoy_3m_avg'].ffill()
    df['futures_oi_missing']          = df['futures_oi_net'].isna().astype(float)
    df['futures_oi_net']              = df['futures_oi_net'].ffill().fillna(0.0)
    df['news_sentiment_missing']      = df['news_sentiment'].isna().astype(float)
    df['news_sentiment']              = df['news_sentiment'].ffill(limit=5)
    df['shareholder_chg_pct_missing'] = df['shareholder_chg_pct'].isna().astype(float)
    df['shareholder_chg_pct']         = df['shareholder_chg_pct'].ffill(limit=7)

    # v7 FinBERT 缺失處理
    df['finbert_missing'] = df['finbert_score'].isna().astype(float)
    for col in ['finbert_score', 'finbert_score_3d', 'finbert_pos', 'news_vol_3d']:
        df[col] = df[col].ffill(limit=5).fillna(0.0)
    df['finbert_trend'] = df['finbert_score_3d'] - df['finbert_score']

    # lag 特徵
    for col in lag_cols:
        for lag in lag_days:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    # 籌碼累積
    for col in roll_cols:
        for w_r in roll_windows:
            df[f'{col}_cum{w_r}'] = (
                df[col].shift(1).rolling(w_r, min_periods=max(1, w_r // 2)).sum()
            )

    # sector momentum
    if sector_rows:
        sec = pd.DataFrame([dict(r) for r in sector_rows])
        sec['date'] = pd.to_datetime(sec['date'])
        sec['close'] = sec['close'].astype(float)
        sec = sec.sort_values(['stock_code', 'date'])
        sec['r1'] = sec.groupby('stock_code')['close'].pct_change(1)
        sec['r5'] = sec.groupby('stock_code')['close'].pct_change(5)
        avg = sec.groupby('date')[['r1', 'r5']].mean().reset_index()
        avg.columns = ['date', 'sector_return_1d', 'sector_return_5d']
        df = df.merge(avg, on='date', how='left')
    else:
        df['sector_return_1d'] = 0.0
        df['sector_return_5d'] = 0.0

    # price pattern features
    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl
    df['hl_ratio']       = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)
    prev_close           = df['close'].shift(1)
    df['gap']            = (df['open'] - prev_close) / prev_close.clip(lower=1e-8)
    ret1d                = df['close'].pct_change(1)
    ret5d                = df['close'].pct_change(5)
    is_up                = (ret1d > 0).astype(float)
    df['up_days_5']      = is_up.shift(1).rolling(5,  min_periods=3).sum()
    df['up_days_10']     = is_up.shift(1).rolling(10, min_periods=5).sum()
    df['rs_1d']          = ret1d - df['sector_return_1d']
    df['rs_5d']          = ret5d - df['sector_return_5d']
    df['futures_oi_net_chg5'] = df['futures_oi_net'].diff(5).fillna(0.0)

    # v6 特徵
    high_52w = df['high'].shift(1).rolling(weeks_52, min_periods=weeks_52_min).max()
    low_52w  = df['low'].shift(1).rolling(weeks_52, min_periods=weeks_52_min).min()
    _range   = (high_52w - low_52w).clip(lower=1e-8)
    df['pos_52w']        = ((df['close'] - low_52w) / _range).fillna(0.0)
    df['high_52w_ratio'] = (df['close'] / high_52w.clip(lower=1e-8)).fillna(0.0)
    df['trust_net_streak']   = _streak_positive(df['trust_net'].shift(1).fillna(0))
    df['foreign_net_streak'] = _streak_positive(df['foreign_net'].shift(1).fillna(0))

    last = df.iloc[[-1]].copy()
    for f in features:
        if f not in last.columns or last[f].isna().any():
            last[f] = 0.0
    for col in scaler_stats:
        if col in last.columns:
            last[col] = last[col].astype(float) / scaler_stats[col]

    # 特徵漂移偵測
    drift_info = None
    if feature_stats and len(df) >= 10:
        try:
            from ml.drift import check_feature_drift
            from notify.line_notify import push_text as _push_text
            drift_info = check_feature_drift(
                df, feature_stats,
                alert_fn=lambda msg: _push_text(f'{msg}\n股票：{stock_code}')
            )
            if drift_info['has_drift']:
                logger.warning(f'[v7 drift] {stock_code}: {drift_info["summary"]}')
        except Exception as e:
            logger.debug(f'[v7 drift] 漂移偵測略過：{e}')

    X      = last[features].astype(float).values
    lgbm_p = float(lgbm_model.predict_proba(X)[0][1])
    xgb_p  = float(xgb_model.predict_proba(X)[0][1])
    cat_p  = float(cat_model.predict_proba(X)[0][1])
    raw    = bw[0] * lgbm_p + bw[1] * xgb_p + bw[2] * cat_p
    prob   = float(calibrator.predict_proba([[raw]])[0][1])
    score  = round(prob * 100, 1)

    history_len = len(df)
    v6_data_ok  = history_len >= weeks_52_min
    has_finbert = float(last['finbert_missing'].iloc[0]) < 0.5

    result = {
        'stock_code':    stock_code,
        'date':          str(df['date'].iloc[-1].date()),
        'probability':   round(prob, 4),
        'score':         score,
        'signal':        _prob_to_signal(prob),
        'lgbm_prob':     round(lgbm_p, 4),
        'xgb_prob':      round(xgb_p, 4),
        'cat_prob':      round(cat_p, 4),
        'raw_blend':     round(raw, 4),
        'blend_weights': {'lgbm': round(bw[0], 3), 'xgb': round(bw[1], 3), 'cat': round(bw[2], 3)},
        'v6_features': {
            'pos_52w':            round(float(last['pos_52w'].iloc[0]), 4),
            'high_52w_ratio':     round(float(last['high_52w_ratio'].iloc[0]), 4),
            'trust_net_streak':   int(last['trust_net_streak'].iloc[0]),
            'foreign_net_streak': int(last['foreign_net_streak'].iloc[0]),
            'data_quality': {
                'ok':           v6_data_ok,
                'history_days': history_len,
                'warning':      None if v6_data_ok
                                else f'歷史資料僅 {history_len} 筆（需 ≥ {weeks_52_min}），52週特徵無效',
            },
        },
        'v7_features': {
            'finbert_score':    round(float(last['finbert_score'].iloc[0]), 4),
            'finbert_score_3d': round(float(last['finbert_score_3d'].iloc[0]), 4),
            'finbert_pos':      round(float(last['finbert_pos'].iloc[0]), 4),
            'news_vol_3d':      int(last['news_vol_3d'].iloc[0]),
            'finbert_trend':    round(float(last['finbert_trend'].iloc[0]), 4),
            'has_finbert_data': has_finbert,
        },
    }
    if drift_info is not None:
        result['drift'] = {'has_drift': drift_info['has_drift'], 'summary': drift_info['summary']}
    return result


def predict_batch(stock_codes: list[str], target_date: str = None, model_version: int = 1) -> list[dict]:
    """批次預測多支股票，結果依機率由高到低排序。"""
    results = []
    for code in stock_codes:
        try:
            results.append(predict_stock(code, target_date, model_version))
        except Exception as e:
            results.append({'stock_code': code, 'error': str(e)})

    ok  = sorted([r for r in results if 'error' not in r], key=lambda x: x['probability'], reverse=True)
    err = [r for r in results if 'error' in r]
    return ok + err


def predict_all_stocks(top_n: int = None, target_date: str = None, model_version: int = 1) -> list[dict]:
    """預測資料庫中所有 active 股票"""
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT stock_code FROM stocks WHERE is_active = TRUE ORDER BY stock_code")
            codes = [r['stock_code'] for r in cur.fetchall()]
    finally:
        conn.close()

    logger.info(f'批次預測 {len(codes)} 支股票（v{model_version}）...')
    results = predict_batch(codes, target_date, model_version)

    if top_n:
        results = [r for r in results if 'error' not in r][:top_n]

    return results


# ── CLI 介面 ──────────────────────────────────────────────────
def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    parser = argparse.ArgumentParser(description='TSIA ML 預測工具')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--code',      help='預測單支股票代號（如 2330）')
    group.add_argument('--watchlist', action='store_true', help='預測監控清單所有股票')
    group.add_argument('--all',       action='store_true', help='預測全部股票')
    parser.add_argument('--date',  help='指定日期 YYYY-MM-DD（預設最新）')
    parser.add_argument('--top',   type=int, default=20, help='--all 模式顯示前 N 筆（預設 20）')
    parser.add_argument('--model', choices=['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7'], default='v7', help='模型版本（預設 v7）')
    args = parser.parse_args()

    mv = {'v1': 1, 'v2': 2, 'v3': 3, 'v4': 4, 'v5': 5, 'v6': 6}.get(args.model, 6)

    if args.code:
        result = predict_stock(args.code, args.date, mv)
        print(f'\n{"─"*40}')
        print(f'股票代號 ：{result["stock_code"]}  (模型 v{mv})')
        print(f'資料日期 ：{result["date"]}')
        print(f'漲超3%機率：{result["probability"]:.4f}  ({result["score"]} 分)')
        print(f'訊號     ：{result["signal"]}')
        if 'cat_prob' in result:
            print(f'LGB/XGB/CAT：{result["lgbm_prob"]:.4f} / {result["xgb_prob"]:.4f} / {result["cat_prob"]:.4f}')
        elif 'lgbm_prob' in result:
            print(f'LGB/XGB  ：{result["lgbm_prob"]:.4f} / {result["xgb_prob"]:.4f}')

    elif args.watchlist:
        conn = get_conn()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute("""
                    SELECT s.stock_code FROM watchlist w
                    JOIN stocks s ON s.id = w.stock_id
                    WHERE w.is_active = TRUE
                """)
                codes = [r['stock_code'] for r in cur.fetchall()]
        finally:
            conn.close()

        if not codes:
            print('監控清單為空')
            return

        print(f'\n預測監控清單 {len(codes)} 支股票（v{mv}）...')
        results = predict_batch(codes, args.date, mv)
        _print_table(results)

    elif args.all:
        results = predict_all_stocks(top_n=args.top, target_date=args.date, model_version=mv)
        _print_table(results)


def _print_table(results: list[dict]):
    print(f'\n{"─"*60}')
    print(f'{"代號":<8} {"日期":<12} {"機率":>8} {"評分":>8} {"訊號":<10}')
    print('─' * 60)
    for r in results:
        if 'error' in r:
            print(f'{r["stock_code"]:<8} {"ERROR":<12} {r["error"][:30]}')
        else:
            print(f'{r["stock_code"]:<8} {r["date"]:<12} {r["probability"]:>8.4f} '
                  f'{r["score"]:>7.1f}分  {r["signal"]}')


if __name__ == '__main__':
    main()
