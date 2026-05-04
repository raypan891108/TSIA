"""
TSIA ML 訓練腳本 — v3 進階版
新增改進：
  1. 價格型態特徵（K線位置、振幅比、跳空缺口、近5/10日上漲天數）
  2. 個股相對強弱（個股漲跌 vs 類股平均的差值）
  3. 樣本時間加權（指數衰減，越近期資料越重要）
  4. CatBoost 加入 Blending（三模型融合）
  5. Platt Scaling 機率校正（提升高門檻精確率）

使用方式：
    python -m ml.train_v3               # 完整訓練（含 Optuna 50 試驗）
    python -m ml.train_v3 --no-optuna   # 跳過 Optuna（較快）
    python -m ml.train_v3 --trials 30   # 自訂試驗次數
"""
import argparse
import logging
import os
import warnings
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
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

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

MODEL_DIR  = Path(__file__).parent / 'models'
MODEL_PATH = MODEL_DIR / 'lgbm_v3.pkl'

# ── 特徵定義 ──────────────────────────────────────────────────
BASE_FEATURES = [
    'ma5_slope', 'ma20_slope', 'price_to_ma20',
    'rsi14', 'k_value', 'd_value', 'kd_diff',
    'macd', 'macd_signal', 'macd_hist',
    'bb_width', 'bb_position',
    'volume_ratio', 'atr14',
    'foreign_net', 'trust_net', 'dealer_net', 'total_net',
]

# v2：lag 特徵
LAG_COLS    = ['rsi14', 'k_value', 'd_value', 'ma5_slope', 'ma20_slope',
               'macd_hist', 'bb_position', 'volume_ratio']
LAG_DAYS    = [5, 10]
LAG_FEATURES = [f'{c}_lag{d}' for c in LAG_COLS for d in LAG_DAYS]

# v2：籌碼累積
ROLL_COLS    = ['foreign_net', 'trust_net', 'total_net']
ROLL_WINDOWS = [5, 10]
ROLL_FEATURES = [f'{c}_cum{w}' for c in ROLL_COLS for w in ROLL_WINDOWS]

# v2：類股動能
SECTOR_FEATURES = ['sector_return_1d', 'sector_return_5d']

# v3 新增：價格型態 + 相對強弱
V3_FEATURES = [
    'close_position',  # 收盤位於日內高低範圍的位置（0=最低, 1=最高）
    'hl_ratio',        # 日內振幅 / 收盤價
    'gap',             # 今日開盤 vs 昨日收盤的缺口比例
    'up_days_5',       # 近 5 日上漲天數（0～5）
    'up_days_10',      # 近 10 日上漲天數（0～10）
    'rs_1d',           # 個股今日報酬 - 類股今日平均報酬
    'rs_5d',           # 個股 5 日報酬 - 類股 5 日平均報酬
]

FEATURES = BASE_FEATURES + LAG_FEATURES + ROLL_FEATURES + SECTOR_FEATURES + V3_FEATURES

SCALE_COLS = (
    ['macd', 'macd_signal', 'macd_hist', 'atr14',
     'foreign_net', 'trust_net', 'dealer_net', 'total_net']
    + ROLL_FEATURES
)

# 時間加權衰減係數（2.0 = 最新資料約為最舊的 7 倍權重）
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


# ── 載入資料（含 OHLC）────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    logger.info('載入資料（含 OHLC + 產業）...')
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
                COALESCE(ii.foreign_net, 0)::float AS foreign_net,
                COALESCE(ii.trust_net,   0)::float AS trust_net,
                COALESCE(ii.dealer_net,  0)::float AS dealer_net,
                COALESCE(ii.total_net,   0)::float AS total_net,
                pl.label
            FROM technical_indicators ti
            JOIN stocks s ON s.id = ti.stock_id
            JOIN price_labels pl
                ON pl.stock_id = ti.stock_id AND pl.date = ti.date
            LEFT JOIN institutional_investors ii
                ON ii.stock_id = ti.stock_id AND ii.date = ti.date
            LEFT JOIN daily_prices dp
                ON dp.stock_id = ti.stock_id AND dp.date = ti.date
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


# ── 特徵工程 ──────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info('特徵工程：lag / 籌碼累積 / 類股動能 / 價格型態 / 相對強弱...')
    df = df.sort_values(['stock_code', 'date']).copy()

    # ── v2 特徵 ───────────────────────────────────────────────
    # Lag 特徵
    for col in LAG_COLS:
        for lag in LAG_DAYS:
            df[f'{col}_lag{lag}'] = df.groupby('stock_code')[col].shift(lag)

    # 籌碼累積（shift 1 避免 look-ahead）
    for col in ROLL_COLS:
        for w in ROLL_WINDOWS:
            df[f'{col}_cum{w}'] = (
                df.groupby('stock_code')[col]
                .transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=max(1, _w // 2)).sum())
            )

    # 日報酬（供 sector + 相對強弱使用）
    df['_ret1d'] = df.groupby('stock_code')['close'].pct_change(1)
    df['_ret5d'] = df.groupby('stock_code')['close'].pct_change(5)

    # 類股動能
    df['sector_return_1d'] = df.groupby(['date', 'industry'])['_ret1d'].transform('mean')
    df['sector_return_5d'] = df.groupby(['date', 'industry'])['_ret5d'].transform('mean')

    # ── v3 新特徵 ─────────────────────────────────────────────
    # 1. 收盤位於日內高低的位置（0=最低, 1=最高）
    hl = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low']) / hl

    # 2. 日內振幅比
    df['hl_ratio'] = (df['high'] - df['low']) / df['close'].clip(lower=1e-8)

    # 3. 跳空缺口（今開 vs 昨收）
    df['_prev_close'] = df.groupby('stock_code')['close'].shift(1)
    df['gap'] = (df['open'] - df['_prev_close']) / df['_prev_close'].clip(lower=1e-8)

    # 4. 近 5/10 日上漲天數（shift 1 避免 look-ahead）
    df['_is_up'] = (_df_ret1d := df.groupby('stock_code')['close'].pct_change(1) > 0).astype(float)
    df['up_days_5']  = df.groupby('stock_code')['_is_up'].transform(
        lambda x: x.shift(1).rolling(5, min_periods=3).sum()
    )
    df['up_days_10'] = df.groupby('stock_code')['_is_up'].transform(
        lambda x: x.shift(1).rolling(10, min_periods=5).sum()
    )

    # 5. 個股相對強弱
    df['rs_1d'] = df['_ret1d'] - df['sector_return_1d']
    df['rs_5d'] = df['_ret5d'] - df['sector_return_5d']

    # 清理暫存欄位
    df = df.drop(columns=['_ret1d', '_ret5d', '_prev_close', '_is_up'])

    return df


# ── 時間加權 ──────────────────────────────────────────────────
def compute_sample_weights(df_train: pd.DataFrame) -> np.ndarray:
    """指數衰減：最新資料權重約為最舊的 e^TIME_DECAY ≈ 7.4 倍"""
    days = (df_train['date'] - df_train['date'].min()).dt.days.values
    total_days = max(days.max(), 1)
    weights = np.exp(TIME_DECAY * days / total_days)
    return weights / weights.mean()  # 正規化，平均權重 = 1


# ── 前處理 ────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=FEATURES)
    if dropped := before - len(df):
        logger.info(f'刪除 {dropped:,} 筆含 NaN（lag/rolling 開頭）')
    return df


# ── 正規化 ────────────────────────────────────────────────────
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
                     w_lgb=0.5, w_xgb=0.3, w_cat=0.2) -> LogisticRegression:
    """Platt Scaling：在驗證集上校正 blend 機率"""
    raw = (w_lgb * lgbm_m.predict_proba(X_val)[:, 1]
           + w_xgb * xgb_m.predict_proba(X_val)[:, 1]
           + w_cat * cat_m.predict_proba(X_val)[:, 1])
    cal = LogisticRegression(C=1.0)
    cal.fit(raw.reshape(-1, 1), y_val)
    cal_auc = roc_auc_score(y_val, cal.predict_proba(raw.reshape(-1, 1))[:, 1])
    logger.info(f'Platt 校正後驗證 AUC：{cal_auc:.4f}')
    return cal


# ── 評估 ──────────────────────────────────────────────────────
def _blend(lgbm_m, xgb_m, cat_m, cal, X,
           w_lgb=0.5, w_xgb=0.3, w_cat=0.2) -> np.ndarray:
    raw = (w_lgb * lgbm_m.predict_proba(X)[:, 1]
           + w_xgb * xgb_m.predict_proba(X)[:, 1]
           + w_cat * cat_m.predict_proba(X)[:, 1])
    return cal.predict_proba(raw.reshape(-1, 1))[:, 1]


def evaluate(lgbm_m, xgb_m, cat_m, cal, df_scaled, name, start, end=None):
    mask = df_scaled['date'] >= start
    if end:
        mask &= df_scaled['date'] <= end
    sub = df_scaled[mask]
    if sub.empty:
        logger.warning(f'{name}: 無資料')
        return

    X, y = sub[FEATURES], sub['label']
    y_prob = _blend(lgbm_m, xgb_m, cat_m, cal, X)
    auc    = roc_auc_score(y, y_prob)

    print(f'\n{"─"*60}')
    print(f'【{name}】{start}~{end or "今日"}  {len(sub):,}筆  LGB50/XGB30/CAT20 + Platt')
    print(f'AUC-ROC：{auc:.4f}')
    print()

    for thr in [0.50, 0.55, 0.60, 0.65]:
        y_pred = (y_prob >= thr).astype(int)
        n_pred = int(y_pred.sum())
        if n_pred == 0:
            continue
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        print(f'  門檻 {thr:.2f} → 預測漲 {n_pred:5,} 支 | '
              f'精確率 {prec:.3f} | 召回率 {rec:.3f} | F1 {f1:.3f}')

    print()
    print(classification_report(y, (y_prob >= 0.50).astype(int),
                                 target_names=['不漲', '漲超3%'], digits=3))


def print_feature_importance(model: lgb.LGBMClassifier):
    imp = (pd.DataFrame({'feature': FEATURES, 'importance': model.feature_importances_})
           .sort_values('importance', ascending=False))
    print(f'\n{"─"*60}')
    print(f'【LightGBM 特徵重要度 Top 20】（共 {len(FEATURES)} 個特徵）')
    print(imp.head(20).to_string(index=False))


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

    # 2. 切分
    train_df = df[df['date'] <= TRAIN_END].copy()
    val_df   = df[(df['date'] >= VAL_START) & (df['date'] <= VAL_END)].copy()
    logger.info(f'訓練集：{len(train_df):,} | 驗證集：{len(val_df):,}')

    # 3. 計算 scale_pos_weight 和時間加權
    pos_rate = train_df['label'].mean()
    spw      = (1 - pos_rate) / pos_rate
    logger.info(f'正樣本比例：{pos_rate*100:.1f}%  scale_pos_weight：{spw:.3f}')

    sample_weights = compute_sample_weights(train_df)
    logger.info(f'時間加權：最新/最舊權重比 ≈ {sample_weights.max()/sample_weights.min():.1f}x')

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

    # 7. Platt Scaling 校正
    logger.info('\n── Platt Scaling 機率校正 ─────────────────────')
    calibrator = train_calibrator(lgbm_model, xgb_model, cat_model, X_val, y_val)

    # 8. 評估
    df_scaled = apply_scaler(df, scaler_stats)
    evaluate(lgbm_model, xgb_model, cat_model, calibrator, df_scaled, '驗證集 2025', VAL_START, VAL_END)
    evaluate(lgbm_model, xgb_model, cat_model, calibrator, df_scaled, '測試集 2026', TEST_START)

    # 9. 特徵重要度
    print_feature_importance(lgbm_model)

    # 10. 儲存
    artifact = {
        'model_version': 3,
        'lgbm_model':    lgbm_model,
        'xgb_model':     xgb_model,
        'cat_model':     cat_model,
        'calibrator':    calibrator,
        'scaler_stats':  scaler_stats,
        'features':      FEATURES,
        'lag_cols':      LAG_COLS,
        'lag_days':      LAG_DAYS,
        'roll_cols':     ROLL_COLS,
        'roll_windows':  ROLL_WINDOWS,
        'blend_weights': (0.5, 0.3, 0.2),   # lgb, xgb, cat
        'time_decay':    TIME_DECAY,
        'train_end':     TRAIN_END,
        'lgbm_params':   lgbm_params,
        'scale_pos_weight': spw,
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info(f'\n✅ 模型儲存 → {MODEL_PATH}')
    print(f'\n特徵總數：{len(FEATURES)} 個（v2 的 42 個 + 新增 {len(V3_FEATURES)} 個）')
    print('執行預測：python -m ml.predict --code 2330 --model v3')


if __name__ == '__main__':
    main()
