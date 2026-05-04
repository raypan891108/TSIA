"""
TSIA ML 訓練腳本 — Week 2 強化版
新增：lag 特徵、籌碼累積、類股動能、Optuna 調優、LightGBM+XGBoost Blending

使用方式：
    python -m ml.train_v2               # 完整訓練（含 Optuna 50 試驗）
    python -m ml.train_v2 --no-optuna   # 跳過調優，使用預設參數（較快）
    python -m ml.train_v2 --trials 30   # 指定 Optuna 試驗次數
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
from dotenv import load_dotenv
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
MODEL_PATH = MODEL_DIR / 'lgbm_v2.pkl'

# ── 特徵定義 ──────────────────────────────────────────────────
BASE_FEATURES = [
    'ma5_slope', 'ma20_slope', 'price_to_ma20',
    'rsi14', 'k_value', 'd_value', 'kd_diff',
    'macd', 'macd_signal', 'macd_hist',
    'bb_width', 'bb_position',
    'volume_ratio', 'atr14',
    'foreign_net', 'trust_net', 'dealer_net', 'total_net',
]

# 新增 lag 特徵
LAG_COLS = ['rsi14', 'k_value', 'd_value', 'ma5_slope', 'ma20_slope',
            'macd_hist', 'bb_position', 'volume_ratio']
LAG_DAYS = [5, 10]
LAG_FEATURES = [f'{c}_lag{d}' for c in LAG_COLS for d in LAG_DAYS]

# 新增籌碼累積特徵（shift 1 避免 look-ahead）
ROLL_COLS    = ['foreign_net', 'trust_net', 'total_net']
ROLL_WINDOWS = [5, 10]
ROLL_FEATURES = [f'{c}_cum{w}' for c in ROLL_COLS for w in ROLL_WINDOWS]

# 新增類股動能特徵
SECTOR_FEATURES = ['sector_return_1d', 'sector_return_5d']

FEATURES = BASE_FEATURES + LAG_FEATURES + ROLL_FEATURES + SECTOR_FEATURES

# 需要 std 正規化的欄位（絕對單位，跨股票差異大）
SCALE_COLS = (
    ['macd', 'macd_signal', 'macd_hist', 'atr14',
     'foreign_net', 'trust_net', 'dealer_net', 'total_net']
    + ROLL_FEATURES
)


# ── 資料庫 ────────────────────────────────────────────────────
def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 載入資料 ──────────────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    logger.info('載入資料（含收盤價與產業）...')
    conn = get_conn()
    try:
        df = pd.read_sql("""
            SELECT
                s.stock_code,
                s.industry,
                ti.date,
                dp.close,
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
    logger.info('特徵工程：lag / 籌碼累積 / 類股動能...')
    df = df.sort_values(['stock_code', 'date']).copy()

    # 1. Lag 特徵
    for col in LAG_COLS:
        for lag in LAG_DAYS:
            df[f'{col}_lag{lag}'] = df.groupby('stock_code')[col].shift(lag)

    # 2. 籌碼累積（shift 1 避免 look-ahead bias）
    for col in ROLL_COLS:
        for w in ROLL_WINDOWS:
            df[f'{col}_cum{w}'] = (
                df.groupby('stock_code')[col]
                .transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=max(1, _w // 2)).sum())
            )

    # 3. 類股動能（同日同產業平均漲跌幅）
    df['_ret1d'] = df.groupby('stock_code')['close'].pct_change(1)
    df['_ret5d'] = df.groupby('stock_code')['close'].pct_change(5)
    df['sector_return_1d'] = df.groupby(['date', 'industry'])['_ret1d'].transform('mean')
    df['sector_return_5d'] = df.groupby(['date', 'industry'])['_ret5d'].transform('mean')
    df = df.drop(columns=['_ret1d', '_ret5d'])

    return df


# ── 前處理 ────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=FEATURES)
    dropped = before - len(df)
    if dropped:
        logger.info(f'刪除 {dropped:,} 筆含 NaN（lag/rolling 開頭資料）')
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
def optuna_tune(X_tr, y_tr, X_val, y_val, n_trials: int, spw: float) -> dict:
    logger.info(f'\n── Optuna 調優（{n_trials} 試驗）──────────────────')

    def objective(trial):
        params = dict(
            objective='binary',
            metric='auc',
            n_estimators=1000,
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            max_depth=trial.suggest_int('max_depth', 4, 8),
            num_leaves=trial.suggest_int('num_leaves', 20, 80),
            min_child_samples=trial.suggest_int('min_child_samples', 20, 100),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 0.01, 2.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 0.01, 2.0, log=True),
            scale_pos_weight=spw,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best.update(dict(
        objective='binary', metric='auc', n_estimators=800,
        scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1,
    ))
    logger.info(f'最佳 AUC：{study.best_value:.4f}')
    logger.info(f'最佳參數：{best}')
    return best


# ── 模型訓練 ──────────────────────────────────────────────────
def train_lgbm(X_tr, y_tr, X_val, y_val, params) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)],
    )
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    logger.info(f'LightGBM 驗證 AUC：{auc:.4f}  best_iter={model.best_iteration_}')
    return model


def train_xgb(X_tr, y_tr, X_val, y_val, spw: float) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        scale_pos_weight=spw,
        eval_metric='auc',
        early_stopping_rounds=100,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    logger.info(f'XGBoost  驗證 AUC：{auc:.4f}  best_iter={model.best_iteration}')
    return model


# ── 評估（含多個閾值）─────────────────────────────────────────
def evaluate(lgbm_model, xgb_model, df_scaled, name, start, end=None, w=0.6):
    mask = df_scaled['date'] >= start
    if end:
        mask &= df_scaled['date'] <= end
    sub = df_scaled[mask]
    if sub.empty:
        logger.warning(f'{name}: 無資料')
        return

    X, y = sub[FEATURES], sub['label']
    lgbm_p = lgbm_model.predict_proba(X)[:, 1]
    xgb_p  = xgb_model.predict_proba(X)[:, 1]
    y_prob = w * lgbm_p + (1 - w) * xgb_p
    auc    = roc_auc_score(y, y_prob)

    print(f'\n{"─"*60}')
    print(f'【{name}】{start}~{end or "今日"}  {len(sub):,}筆')
    print(f'AUC-ROC：{auc:.4f}  (LGB {w:.0%} + XGB {1-w:.0%})')
    print()

    for threshold in [0.50, 0.55, 0.60, 0.65]:
        y_pred = (y_prob >= threshold).astype(int)
        n_pred = y_pred.sum()
        if n_pred == 0:
            continue
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        print(f'  門檻 {threshold:.2f} → 預測漲 {n_pred:5,} 支 | '
              f'精確率 {prec:.3f} | 召回率 {rec:.3f} | F1 {f1:.3f}')

    print()
    y_pred = (y_prob >= 0.50).astype(int)
    print(classification_report(y, y_pred, target_names=['不漲', '漲超3%'], digits=3))


def print_feature_importance(model: lgb.LGBMClassifier):
    imp = (
        pd.DataFrame({'feature': FEATURES, 'importance': model.feature_importances_})
        .sort_values('importance', ascending=False)
    )
    print(f'\n{"─"*60}')
    print(f'【LightGBM 特徵重要度 Top 20】（共 {len(FEATURES)} 個特徵）')
    print(imp.head(20).to_string(index=False))


# ── 主程式 ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-optuna', action='store_true', help='跳過 Optuna')
    parser.add_argument('--trials',    type=int, default=50,  help='Optuna 試驗次數')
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

    # 3. 從資料自動計算 scale_pos_weight（比 hardcode 更準確）
    pos_rate = train_df['label'].mean()
    spw = (1 - pos_rate) / pos_rate
    logger.info(f'訓練正樣本比例：{pos_rate*100:.1f}%  scale_pos_weight：{spw:.3f}')

    # 4. 正規化（只從訓練集 fit）
    scaler_stats = fit_scaler(train_df)
    train_s = apply_scaler(train_df, scaler_stats)
    val_s   = apply_scaler(val_df,   scaler_stats)
    X_tr, y_tr   = train_s[FEATURES], train_s['label']
    X_val, y_val = val_s[FEATURES],   val_s['label']

    # 5. Optuna 或預設參數
    if args.no_optuna:
        lgbm_params = dict(
            objective='binary', metric='auc', n_estimators=800,
            learning_rate=0.05, max_depth=6, num_leaves=31,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1,
            scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1,
        )
    else:
        lgbm_params = optuna_tune(X_tr, y_tr, X_val, y_val, args.trials, spw)

    # 6. 訓練兩個模型
    logger.info('\n── 訓練 LightGBM ──────────────────────────────')
    lgbm_model = train_lgbm(X_tr, y_tr, X_val, y_val, lgbm_params)

    logger.info('\n── 訓練 XGBoost ───────────────────────────────')
    xgb_model = train_xgb(X_tr, y_tr, X_val, y_val, spw)

    # 7. 評估（對整個 df 套 scaler）
    df_scaled = apply_scaler(df, scaler_stats)
    evaluate(lgbm_model, xgb_model, df_scaled, '驗證集 2025', VAL_START, VAL_END)
    evaluate(lgbm_model, xgb_model, df_scaled, '測試集 2026', TEST_START)

    # 8. 特徵重要度
    print_feature_importance(lgbm_model)

    # 9. 儲存
    artifact = {
        'model_version': 2,
        'lgbm_model':    lgbm_model,
        'xgb_model':     xgb_model,
        'scaler_stats':  scaler_stats,
        'features':      FEATURES,
        'lag_cols':      LAG_COLS,
        'lag_days':      LAG_DAYS,
        'roll_cols':     ROLL_COLS,
        'roll_windows':  ROLL_WINDOWS,
        'blend_weight':  0.6,
        'train_end':     TRAIN_END,
        'lgbm_params':   lgbm_params,
        'scale_pos_weight': spw,
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info(f'\n✅ 模型儲存 → {MODEL_PATH}')
    print(f'\n特徵總數：{len(FEATURES)} 個（v1 的 {len(BASE_FEATURES)} 個 + 新增 {len(FEATURES)-len(BASE_FEATURES)} 個）')
    print('執行預測：python -m ml.predict --code 2330 --model v2')


if __name__ == '__main__':
    main()
