"""
TSIA ML 訓練腳本 — v5
在 v4（59 特徵）基礎上加入以下改進：

  1. 動態混合權重：根據各模型在驗證集的 AUC 比例動態計算 LGB/XGB/CAT 混合權重
  2. Precision-Recall 評估：新增 AP score（PR AUC），更適合不平衡標籤
  3. 回測模擬：測試集上模擬實際交易，輸出勝率 / 平均報酬 / Sharpe / 最大回撤
  4. 特徵漂移基線：儲存訓練集特徵統計（mean/std/quantile），供 ml/drift.py 使用

特徵與 v4 完全相同（59 個），只有訓練邏輯改進。

使用方式：
    python -m ml.train_v5               # 完整訓練（含 Optuna 50 試驗）
    python -m ml.train_v5 --no-optuna   # 跳過 Optuna（較快）
    python -m ml.train_v5 --trials 30   # 自訂試驗次數
"""
import argparse
import logging
import os
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import psycopg2
import xgboost as xgb
from catboost import CatBoostClassifier
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

# ── 時間切分 ──────────────────────────────────────────────────
TRAIN_END  = '2024-12-31'
VAL_START  = '2025-01-01'
VAL_END    = '2025-12-31'
TEST_START = '2026-01-01'
LABEL_LAG_DAYS = 5  # 標籤邊界緩衝（price_labels 需要 T+3 個交易日）

MODEL_DIR  = Path(__file__).parent / 'models'
MODEL_PATH = MODEL_DIR / 'lgbm_v5.pkl'

# ── 特徵定義（與 v4 相同）─────────────────────────────────────
BASE_FEATURES = [
    'ma5_slope', 'ma20_slope', 'price_to_ma20',
    'rsi14', 'k_value', 'd_value', 'kd_diff',
    'macd', 'macd_signal', 'macd_hist',
    'bb_width', 'bb_position',
    'volume_ratio', 'atr14',
    'foreign_net', 'trust_net', 'dealer_net', 'total_net',
]

LAG_COLS    = ['rsi14', 'k_value', 'd_value', 'ma5_slope', 'ma20_slope',
               'macd_hist', 'bb_position', 'volume_ratio']
LAG_DAYS    = [5, 10]
LAG_FEATURES = [f'{c}_lag{d}' for c in LAG_COLS for d in LAG_DAYS]

ROLL_COLS    = ['foreign_net', 'trust_net', 'total_net']
ROLL_WINDOWS = [5, 10]
ROLL_FEATURES = [f'{c}_cum{w}' for c in ROLL_COLS for w in ROLL_WINDOWS]

SECTOR_FEATURES = ['sector_return_1d', 'sector_return_5d']

V3_FEATURES = [
    'close_position', 'hl_ratio', 'gap',
    'up_days_5', 'up_days_10',
    'rs_1d', 'rs_5d',
]

V4_BASE_FEATURES = [
    'revenue_yoy', 'revenue_yoy_3m_avg',
    'futures_oi_net', 'futures_oi_net_chg5',
    'news_sentiment', 'shareholder_chg_pct',
]

V4_MISSING_FEATURES = [
    'revenue_yoy_missing', 'futures_oi_missing',
    'news_sentiment_missing', 'shareholder_chg_pct_missing',
]

V4_FEATURES = V4_BASE_FEATURES + V4_MISSING_FEATURES

FEATURES = BASE_FEATURES + LAG_FEATURES + ROLL_FEATURES + SECTOR_FEATURES + V3_FEATURES + V4_FEATURES

SCALE_COLS = (
    ['macd', 'macd_signal', 'macd_hist', 'atr14',
     'foreign_net', 'trust_net', 'dealer_net', 'total_net']
    + ROLL_FEATURES
    + ['futures_oi_net', 'futures_oi_net_chg5']
)

TIME_DECAY = 2.0


# ── 資料庫 ────────────────────────────────────────────────────
def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 載入資料（含 max_return_3d 供回測使用）──────────────────
def load_dataset() -> pd.DataFrame:
    logger.info('載入資料（含 OHLC + 產業 + 月營收 + 期貨 OI + 情緒 + 籌碼 + 實際報酬）...')
    conn = get_conn()
    try:
        df = pd.read_sql("""
            SELECT
                s.stock_code,
                s.industry,
                ti.date,
                dp.open, dp.high, dp.low, dp.close,
                ti.ma5_slope, ti.ma20_slope, ti.price_to_ma20,
                ti.rsi14,
                ti.macd, ti.macd_signal, ti.macd_hist,
                ti.bb_width, ti.bb_position,
                ti.k_value, ti.d_value, ti.kd_diff,
                ti.volume_ratio, ti.atr14,
                COALESCE(ii.foreign_net, 0)::float  AS foreign_net,
                COALESCE(ii.trust_net,   0)::float  AS trust_net,
                COALESCE(ii.dealer_net,  0)::float  AS dealer_net,
                COALESCE(ii.total_net,   0)::float  AS total_net,
                pl.label,
                pl.max_return_3d::float             AS max_return_3d,
                -- v4 資料源特徵（保留 NULL，Python 端建立 is_missing 旗標再 ffill）
                mr.revenue_yoy::float               AS revenue_yoy,
                mr3.revenue_yoy_3m_avg::float       AS revenue_yoy_3m_avg,
                mi.futures_oi_net::float            AS futures_oi_net,
                ns.news_sentiment::float            AS news_sentiment,
                ss.shareholder_chg_pct::float       AS shareholder_chg_pct
            FROM technical_indicators ti
            JOIN stocks s ON s.id = ti.stock_id
            JOIN price_labels pl
                ON pl.stock_id = ti.stock_id AND pl.date = ti.date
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
            -- 新聞情緒：T-1~T-6 日（不含當日）
            LEFT JOIN LATERAL (
                SELECT AVG(sentiment_score)::float AS news_sentiment
                FROM news_sentiment
                WHERE stock_id = ti.stock_id
                  AND date BETWEEN ti.date - INTERVAL '6 days' AND ti.date - INTERVAL '1 day'
            ) ns ON TRUE
            LEFT JOIN LATERAL (
                SELECT change_pct::float AS shareholder_chg_pct
                FROM shareholder_stats
                WHERE stock_id = ti.stock_id
                  AND date <= ti.date
                ORDER BY date DESC
                LIMIT 1
            ) ss ON TRUE
            WHERE pl.is_filled = TRUE
              AND pl.label IS NOT NULL
            ORDER BY s.stock_code, ti.date
        """, conn)
    finally:
        conn.close()

    df['date'] = pd.to_datetime(df['date'])
    logger.info(
        f'載入 {len(df):,} 筆 | {df["stock_code"].nunique()} 支 | '
        f'{df["date"].min().date()} ~ {df["date"].max().date()}'
    )
    return df


# ── 特徵工程（與 v4 相同）────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info('特徵工程：lag / 籌碼累積 / 類股動能 / 價格型態 / 相對強弱 / v4 缺失旗標+ffill...')
    df = df.sort_values(['stock_code', 'date']).copy()

    for col in LAG_COLS:
        for lag in LAG_DAYS:
            df[f'{col}_lag{lag}'] = df.groupby('stock_code')[col].shift(lag)

    for col in ROLL_COLS:
        for w in ROLL_WINDOWS:
            df[f'{col}_cum{w}'] = (
                df.groupby('stock_code')[col]
                .transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=max(1, _w // 2)).sum())
            )

    df['_ret1d'] = df.groupby('stock_code')['close'].pct_change(1)
    df['_ret5d'] = df.groupby('stock_code')['close'].pct_change(5)
    df['sector_return_1d'] = df.groupby(['date', 'industry'])['_ret1d'].transform('mean')
    df['sector_return_5d'] = df.groupby(['date', 'industry'])['_ret5d'].transform('mean')

    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl
    df['hl_ratio']       = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)
    df['_prev_close']    = df.groupby('stock_code')['close'].shift(1)
    df['gap']            = (df['open'] - df['_prev_close']) / df['_prev_close'].clip(lower=1e-8)
    df['_is_up'] = (df.groupby('stock_code')['close'].pct_change(1) > 0).astype(float)
    df['up_days_5']  = df.groupby('stock_code')['_is_up'].transform(
        lambda x: x.shift(1).rolling(5, min_periods=3).sum()
    )
    df['up_days_10'] = df.groupby('stock_code')['_is_up'].transform(
        lambda x: x.shift(1).rolling(10, min_periods=5).sum()
    )
    df['rs_1d'] = df['_ret1d'] - df['sector_return_1d']
    df['rs_5d'] = df['_ret5d'] - df['sector_return_5d']
    df = df.drop(columns=['_ret1d', '_ret5d', '_prev_close', '_is_up'])

    # v4 缺失值語意：先建旗標，再 forward-fill
    df['revenue_yoy_missing']         = df['revenue_yoy'].isna().astype(float)
    df['revenue_yoy']                  = df.groupby('stock_code')['revenue_yoy'].transform('ffill')
    df['revenue_yoy_3m_avg']           = df.groupby('stock_code')['revenue_yoy_3m_avg'].transform('ffill')

    df['futures_oi_missing']           = df['futures_oi_net'].isna().astype(float)
    df['futures_oi_net']               = df['futures_oi_net'].ffill()

    df['news_sentiment_missing']       = df['news_sentiment'].isna().astype(float)
    df['news_sentiment']               = df.groupby('stock_code')['news_sentiment'].transform(
        lambda x: x.ffill(limit=5)
    )

    df['shareholder_chg_pct_missing']  = df['shareholder_chg_pct'].isna().astype(float)
    df['shareholder_chg_pct']          = df.groupby('stock_code')['shareholder_chg_pct'].transform(
        lambda x: x.ffill(limit=7)
    )

    df['futures_oi_net'] = df['futures_oi_net'].fillna(0.0)
    date_fu = (df.drop_duplicates('date')[['date', 'futures_oi_net']]
               .sort_values('date').copy())
    date_fu['futures_oi_net_chg5'] = date_fu['futures_oi_net'].diff(5)
    df = df.merge(date_fu[['date', 'futures_oi_net_chg5']], on='date', how='left')

    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    for col in V4_BASE_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    core_features = BASE_FEATURES + LAG_FEATURES + ROLL_FEATURES + SECTOR_FEATURES + V3_FEATURES
    before = len(df)
    df = df.dropna(subset=core_features)
    if dropped := before - len(df):
        logger.info(f'刪除 {dropped:,} 筆含 NaN（lag/rolling 開頭）')
    return df


def compute_sample_weights(df_train: pd.DataFrame) -> np.ndarray:
    days = (df_train['date'] - df_train['date'].min()).dt.days.values
    total_days = max(days.max(), 1)
    weights = np.exp(TIME_DECAY * days / total_days)
    return weights / weights.mean()


def fit_scaler(df_train: pd.DataFrame) -> dict:
    return {
        col: max(float(df_train[col].std()), 1e-8)
        for col in SCALE_COLS if col in df_train.columns
    }


def apply_scaler(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for col, std in stats.items():
        if col in df.columns:
            df[col] = df[col] / std
    return df


# ── v5 新增：特徵統計基線（供漂移偵測使用）─────────────────
def compute_feature_stats(df: pd.DataFrame) -> dict:
    """計算訓練集各特徵的統計基線，供 ml/drift.py 做漂移偵測"""
    stats = {}
    for feat in FEATURES:
        if feat not in df.columns:
            continue
        col = df[feat].dropna()
        if col.empty:
            continue
        stats[feat] = {
            'mean': float(col.mean()),
            'std':  float(col.std()),
            'p10':  float(col.quantile(0.10)),
            'p25':  float(col.quantile(0.25)),
            'p50':  float(col.quantile(0.50)),
            'p75':  float(col.quantile(0.75)),
            'p90':  float(col.quantile(0.90)),
        }
    return stats


# ── v5 新增：動態混合權重 ────────────────────────────────────
def compute_blend_weights(lgbm_m, xgb_m, cat_m,
                          X_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float, float]:
    """根據各模型在驗證集的 AUC 比例動態決定混合權重"""
    auc_l = roc_auc_score(y_val, lgbm_m.predict_proba(X_val)[:, 1])
    auc_x = roc_auc_score(y_val, xgb_m.predict_proba(X_val)[:, 1])
    auc_c = roc_auc_score(y_val, cat_m.predict_proba(X_val)[:, 1])
    total = auc_l + auc_x + auc_c
    w_l, w_x, w_c = auc_l / total, auc_x / total, auc_c / total
    logger.info(
        f'動態混合權重 → LGB {w_l:.3f} XGB {w_x:.3f} CAT {w_c:.3f}  '
        f'（AUC: {auc_l:.4f} / {auc_x:.4f} / {auc_c:.4f}）'
    )
    return w_l, w_x, w_c


# ── Optuna 調優 ───────────────────────────────────────────────
def optuna_tune(X_tr, y_tr, sw_tr, X_val, y_val, n_trials: int, spw: float) -> dict:
    logger.info(f'\n── Optuna 調優（{n_trials} 試驗）──────────────────')

    def objective(trial):
        params = dict(
            objective='binary', metric='auc', n_estimators=1000,
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            max_depth=trial.suggest_int('max_depth', 4, 8),
            num_leaves=trial.suggest_int('num_leaves', 20, 80),
            min_child_samples=trial.suggest_int('min_child_samples', 20, 100),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 0.01, 2.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 0.01, 2.0, log=True),
            scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1,
        )
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr, sample_weight=sw_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best.update(dict(
        objective='binary', metric='auc', n_estimators=800,
        scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1,
    ))
    logger.info(f'最佳 AUC：{study.best_value:.4f}')
    return best


# ── 模型訓練 ──────────────────────────────────────────────────
def train_lgbm(X_tr, y_tr, sw_tr, X_val, y_val, params) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**params)
    model.fit(X_tr, y_tr, sample_weight=sw_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    logger.info(f'LightGBM 驗證 AUC：{auc:.4f}  best_iter={model.best_iteration_}')
    return model


def train_xgb(X_tr, y_tr, sw_tr, X_val, y_val, spw: float) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=800, learning_rate=0.05, max_depth=6,
        min_child_weight=30, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, scale_pos_weight=spw,
        eval_metric='auc', early_stopping_rounds=100,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr, y_tr, sample_weight=sw_tr,
              eval_set=[(X_val, y_val)], verbose=100)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    logger.info(f'XGBoost  驗證 AUC：{auc:.4f}  best_iter={model.best_iteration}')
    return model


def train_cat(X_tr, y_tr, sw_tr, X_val, y_val, spw: float) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=800, learning_rate=0.05, depth=6,
        loss_function='Logloss', eval_metric='AUC',
        early_stopping_rounds=100,
        scale_pos_weight=spw, random_seed=42,
        thread_count=-1, verbose=100,
    )
    model.fit(X_tr, y_tr, sample_weight=sw_tr,
              eval_set=(X_val, y_val))
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    logger.info(f'CatBoost 驗證 AUC：{auc:.4f}  best_iter={model.best_iteration_}')
    return model


def train_calibrator(lgbm_m, xgb_m, cat_m, X_val, y_val,
                     w_lgb: float, w_xgb: float, w_cat: float) -> LogisticRegression:
    raw = (w_lgb * lgbm_m.predict_proba(X_val)[:, 1]
           + w_xgb * xgb_m.predict_proba(X_val)[:, 1]
           + w_cat * cat_m.predict_proba(X_val)[:, 1])
    cal = LogisticRegression(C=1.0)
    cal.fit(raw.reshape(-1, 1), y_val)
    cal_auc = roc_auc_score(y_val, cal.predict_proba(raw.reshape(-1, 1))[:, 1])
    logger.info(f'Platt 校正後驗證 AUC：{cal_auc:.4f}')
    return cal


# ── 評估（v5：新增 AP score）─────────────────────────────────
def _blend(lgbm_m, xgb_m, cat_m, cal, X,
           w_lgb: float, w_xgb: float, w_cat: float) -> np.ndarray:
    raw = (w_lgb * lgbm_m.predict_proba(X)[:, 1]
           + w_xgb * xgb_m.predict_proba(X)[:, 1]
           + w_cat * cat_m.predict_proba(X)[:, 1])
    return cal.predict_proba(raw.reshape(-1, 1))[:, 1]


def evaluate(lgbm_m, xgb_m, cat_m, cal, df_scaled, name, start, end=None,
             w_lgb=0.5, w_xgb=0.3, w_cat=0.2):
    mask = df_scaled['date'] >= start
    if end:
        mask &= df_scaled['date'] <= end
    sub = df_scaled[mask]
    if sub.empty:
        logger.warning(f'{name}: 無資料')
        return

    X, y = sub[FEATURES].values, sub['label'].values
    y_prob = _blend(lgbm_m, xgb_m, cat_m, cal, X, w_lgb, w_xgb, w_cat)
    auc = roc_auc_score(y, y_prob)
    ap  = average_precision_score(y, y_prob)

    print(f'\n{"─"*65}')
    print(f'【{name}】{start}~{end or "今日"}  {len(sub):,}筆')
    print(f'AUC-ROC：{auc:.4f}  |  AP（PR AUC）：{ap:.4f}  '
          f'[正樣本比例 {y.mean()*100:.1f}%]')
    print()

    for thr in [0.50, 0.55, 0.60, 0.65, 0.70]:
        y_pred = (y_prob >= thr).astype(int)
        n_pred = int(y_pred.sum())
        if n_pred == 0:
            continue
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        print(f'  門檻 {thr:.2f} → 預測漲 {n_pred:5,} 支 | '
              f'Precision {prec:.3f} | Recall {rec:.3f} | F1 {f1:.3f}')

    print()
    print(classification_report(y, (y_prob >= 0.50).astype(int),
                                 target_names=['不漲', '漲超3%'], digits=3))
    return y_prob, sub


# ── v5 新增：回測模擬 ─────────────────────────────────────────
def backtest(df_test: pd.DataFrame, y_prob: np.ndarray,
             thresholds: list[float] = None):
    """
    模擬交易回測（測試集）：
    - 買入條件：模型分數 >= threshold
    - 收益代理：max_return_3d（3 日最大漲幅，樂觀估計）
    - 成本：0.1%（手續費 + 稅）
    - 指標：訊號數、勝率、均報酬、Sharpe ratio、最大回撤
    """
    if thresholds is None:
        thresholds = [0.55, 0.60, 0.65, 0.70]

    df = df_test.copy()
    df['prob'] = y_prob
    COST = 0.001  # 0.1%

    if 'max_return_3d' not in df.columns or df['max_return_3d'].isna().all():
        logger.warning('缺少 max_return_3d，跳過回測')
        return

    print(f'\n{"─"*75}')
    print('【回測模擬（測試集）】  持有 3 日 | 成本 0.1% | 收益 = max_return_3d（樂觀）')
    print(f'{"門檻":>6}  {"訊號數":>8}  {"勝率":>8}  {"均報酬":>10}  {"年化Sharpe":>12}  {"最大回撤":>10}')
    print('─' * 75)

    for thr in thresholds:
        signals = df[df['prob'] >= thr].copy()
        if len(signals) < 10:
            continue

        returns = signals['max_return_3d'].fillna(0.0) - COST
        win_rate = (signals['label'] == 1).mean()
        avg_ret  = returns.mean()
        # Sharpe：假設每年約 250 個交易日，3 日一次交易，年化係數 sqrt(250/3)
        sharpe   = avg_ret / (returns.std() + 1e-9) * np.sqrt(250 / 3)

        # 最大回撤（按時間序列累積淨值）
        cum = (1 + returns.reset_index(drop=True)).cumprod()
        running_max = cum.cummax()
        max_dd = ((running_max - cum) / running_max).max()

        print(f'{thr:.2f}   {len(signals):>8,}  {win_rate:>7.1%}  '
              f'{avg_ret:>+9.2%}  {sharpe:>11.2f}  {max_dd:>9.1%}')

    print()


def print_feature_importance(model: lgb.LGBMClassifier):
    imp = (pd.DataFrame({'feature': FEATURES, 'importance': model.feature_importances_})
           .sort_values('importance', ascending=False))
    print(f'\n{"─"*60}')
    print(f'【LightGBM 特徵重要度 Top 20】（共 {len(FEATURES)} 個特徵）')
    print(imp.head(20).to_string(index=False))

    v4_imp = imp[imp['feature'].isin(V4_FEATURES)]
    if not v4_imp.empty:
        print(f'\n【v4 特徵重要度（含缺失旗標）】')
        print(v4_imp.to_string(index=False))


# ── 主程式 ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-optuna', action='store_true')
    parser.add_argument('--trials',    type=int, default=50)
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 載入 + 特徵工程 + 清理
    df = load_dataset()
    df = engineer_features(df)
    df = preprocess(df)
    logger.info(f'最終資料集：{len(df):,} 筆，{len(FEATURES)} 個特徵')

    # 2. 切分（標籤邊界緩衝）
    label_cutoff = (pd.Timestamp(TRAIN_END) - pd.Timedelta(days=LABEL_LAG_DAYS)).strftime('%Y-%m-%d')
    train_df = df[df['date'] <= label_cutoff].copy()
    val_df   = df[(df['date'] >= VAL_START) & (df['date'] <= VAL_END)].copy()
    test_df  = df[df['date'] >= TEST_START].copy()
    logger.info(
        f'訓練集：{label_cutoff} 前 {len(train_df):,} 筆 | '
        f'驗證集：{len(val_df):,} 筆 | '
        f'測試集：{len(test_df):,} 筆'
    )

    # 3. scale_pos_weight 和時間加權
    pos_rate = train_df['label'].mean()
    spw      = (1 - pos_rate) / pos_rate
    logger.info(f'正樣本比例：{pos_rate*100:.1f}%  scale_pos_weight：{spw:.3f}')

    sample_weights = compute_sample_weights(train_df)

    # 4. 正規化
    scaler_stats = fit_scaler(train_df)
    train_s = apply_scaler(train_df, scaler_stats)
    val_s   = apply_scaler(val_df,   scaler_stats)
    X_tr, y_tr   = train_s[FEATURES].values, train_s['label'].values
    X_val, y_val = val_s[FEATURES].values,   val_s['label'].values

    # 5. LightGBM Optuna 調優
    if args.no_optuna:
        lgbm_params = dict(
            objective='binary', metric='auc', n_estimators=800,
            learning_rate=0.05, max_depth=6, num_leaves=31,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1,
            scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1,
        )
    else:
        lgbm_params = optuna_tune(X_tr, y_tr, sample_weights, X_val, y_val, args.trials, spw)

    # 6. 訓練三個模型
    logger.info('\n── 訓練 LightGBM ──────────────────────────────')
    lgbm_model = train_lgbm(X_tr, y_tr, sample_weights, X_val, y_val, lgbm_params)

    logger.info('\n── 訓練 XGBoost ───────────────────────────────')
    xgb_model = train_xgb(X_tr, y_tr, sample_weights, X_val, y_val, spw)

    logger.info('\n── 訓練 CatBoost ──────────────────────────────')
    cat_model = train_cat(X_tr, y_tr, sample_weights, X_val, y_val, spw)

    # 7. v5：動態計算混合權重
    logger.info('\n── 動態混合權重計算 ───────────────────────────')
    w_lgb, w_xgb, w_cat = compute_blend_weights(lgbm_model, xgb_model, cat_model, X_val, y_val)

    # 8. Platt Scaling 校正
    logger.info('\n── Platt Scaling 機率校正 ─────────────────────')
    calibrator = train_calibrator(lgbm_model, xgb_model, cat_model,
                                   X_val, y_val, w_lgb, w_xgb, w_cat)

    # 9. 評估（含 PR AUC）
    df_scaled = apply_scaler(df, scaler_stats)
    evaluate(lgbm_model, xgb_model, cat_model, calibrator, df_scaled,
             '驗證集 2025', VAL_START, VAL_END, w_lgb, w_xgb, w_cat)

    result = evaluate(lgbm_model, xgb_model, cat_model, calibrator, df_scaled,
                      '測試集 2026', TEST_START, w_lgb=w_lgb, w_xgb=w_xgb, w_cat=w_cat)

    # 10. v5：回測模擬（測試集）
    if result is not None:
        y_prob_test, sub_test = result
        backtest(sub_test, y_prob_test)

    # 11. 特徵重要度
    print_feature_importance(lgbm_model)

    # 12. v5：計算特徵統計基線（供漂移偵測）
    logger.info('計算訓練集特徵統計基線（drift detection）...')
    feature_stats = compute_feature_stats(train_s)

    # 13. 儲存
    artifact = {
        'model_version':        5,
        'train_timestamp':      datetime.now().isoformat(),
        'lgbm_model':           lgbm_model,
        'xgb_model':            xgb_model,
        'cat_model':            cat_model,
        'calibrator':           calibrator,
        'scaler_stats':         scaler_stats,
        'features':             FEATURES,
        'v4_base_features':     V4_BASE_FEATURES,
        'v4_missing_features':  V4_MISSING_FEATURES,
        'lag_cols':             LAG_COLS,
        'lag_days':             LAG_DAYS,
        'roll_cols':            ROLL_COLS,
        'roll_windows':         ROLL_WINDOWS,
        'blend_weights':        (w_lgb, w_xgb, w_cat),   # 動態計算
        'time_decay':           TIME_DECAY,
        'train_end':            TRAIN_END,
        'label_lag_days':       LABEL_LAG_DAYS,
        'news_sentiment_lag':   '前 5 日（T-1~T-6），不含當日',
        'lgbm_params':          lgbm_params,
        'scale_pos_weight':     spw,
        'feature_stats':        feature_stats,    # 供 drift.py 使用
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info(f'\n✅ 模型儲存 → {MODEL_PATH}')
    logger.info(f'   動態混合權重：LGB {w_lgb:.3f} / XGB {w_xgb:.3f} / CAT {w_cat:.3f}')
    print(f'\n特徵總數：{len(FEATURES)} 個（v3 的 49 個 + v4 資料源 {len(V4_BASE_FEATURES)} 個 + 缺失旗標 {len(V4_MISSING_FEATURES)} 個）')
    print('執行預測：python -m ml.predict --code 2330 --model v5')


if __name__ == '__main__':
    main()
