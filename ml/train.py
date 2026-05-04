"""
TSIA ML 模型訓練腳本 — Week 1 Baseline
LightGBM 二元分類：預測個股 3 日內漲幅是否超過 3%

使用方式：
    cd /Users/ray/Desktop/test/tsia
    source venv/bin/activate
    python -m ml.train            # 完整訓練（含 walk-forward CV）
    python -m ml.train --no-cv    # 跳過 CV，直接訓練最終模型
"""
import argparse
import logging
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

# ── 特徵定義 ──────────────────────────────────────────────────
# 排除絕對價格欄位（ma5/ma20/bb_upper 等），保留比例型、正規化型特徵
FEATURES = [
    # 趨勢
    'ma5_slope', 'ma20_slope', 'price_to_ma20',
    # 動能
    'rsi14', 'k_value', 'd_value', 'kd_diff',
    # MACD（以全域 std 正規化）
    'macd', 'macd_signal', 'macd_hist',
    # 布林通道
    'bb_width', 'bb_position',
    # 量能
    'volume_ratio',
    # 波動度（以全域 std 正規化）
    'atr14',
    # 籌碼（以全域 std 正規化）
    'foreign_net', 'trust_net', 'dealer_net', 'total_net',
]

# 需要正規化的欄位（絕對單位，跨股票差異大）
SCALE_COLS = ['macd', 'macd_signal', 'macd_hist', 'atr14',
              'foreign_net', 'trust_net', 'dealer_net', 'total_net']

# ── 時間切分 ──────────────────────────────────────────────────
TRAIN_END  = '2024-12-31'
VAL_START  = '2025-01-01'
VAL_END    = '2025-12-31'
TEST_START = '2026-01-01'

# ── 模型儲存路徑 ──────────────────────────────────────────────
MODEL_DIR  = Path(__file__).parent / 'models'
MODEL_PATH = MODEL_DIR / 'lgbm_baseline.pkl'

# ── LightGBM 超參數 ───────────────────────────────────────────
# scale_pos_weight = neg / pos = 65.09 / 34.91 ≈ 1.87（處理類別不均衡）
LGBM_PARAMS = dict(
    objective='binary',
    metric='auc',
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=1.87,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


# ── 資料庫連線 ────────────────────────────────────────────────
def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 資料載入 ──────────────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    logger.info('從資料庫載入訓練資料...')
    conn = get_conn()
    try:
        df = pd.read_sql("""
            SELECT
                s.stock_code,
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
                COALESCE(ii.total_net,   0)::float AS total_net,
                pl.label
            FROM technical_indicators ti
            JOIN stocks s ON s.id = ti.stock_id
            JOIN price_labels pl
                ON pl.stock_id = ti.stock_id AND pl.date = ti.date
            LEFT JOIN institutional_investors ii
                ON ii.stock_id = ti.stock_id AND ii.date = ti.date
            WHERE pl.is_filled = TRUE
              AND pl.label IS NOT NULL
            ORDER BY ti.date, s.stock_code
        """, conn)
    finally:
        conn.close()

    df['date'] = pd.to_datetime(df['date'])
    logger.info(f'載入 {len(df):,} 筆 | {df["stock_code"].nunique()} 支股票 '
                f'| {df["date"].min().date()} ~ {df["date"].max().date()}')
    return df


# ── 前處理 ────────────────────────────────────────────────────
def fit_scaler(df_train: pd.DataFrame) -> dict:
    """從訓練集計算正規化參數（只用訓練資料，避免資料洩漏）"""
    stats = {}
    for col in SCALE_COLS:
        std = float(df_train[col].std())
        stats[col] = std if std > 0 else 1.0
    return stats


def apply_scaler(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for col, std in stats.items():
        df[col] = df[col] / std
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=FEATURES)
    if (dropped := before - len(df)) > 0:
        logger.info(f'刪除 {dropped:,} 筆含 NaN 資料')
    return df


# ── Walk-forward 交叉驗證 ─────────────────────────────────────
def walk_forward_cv(df: pd.DataFrame, n_folds: int = 5) -> list[float]:
    """
    Expanding-window walk-forward CV（在訓練集 2020-2024 內執行）
    每一折：用更多歷史資料訓練，驗證下一個半年
    """
    logger.info('\n── Walk-Forward 交叉驗證 ──────────────────')
    train_df = df[df['date'] <= TRAIN_END].copy()

    min_date = train_df['date'].min()
    max_date = train_df['date'].max()
    total_months = (max_date.year - min_date.year) * 12 + (max_date.month - min_date.month)
    fold_months = total_months // (n_folds + 1)

    auc_scores = []
    for fold in range(1, n_folds + 1):
        val_start = min_date + pd.DateOffset(months=fold * fold_months)
        val_end   = val_start + pd.DateOffset(months=fold_months)

        fold_train = train_df[train_df['date'] < val_start]
        fold_val   = train_df[(train_df['date'] >= val_start) & (train_df['date'] < val_end)]

        if len(fold_train) < 5000 or len(fold_val) < 500:
            continue

        # 正規化（只從該折訓練集 fit）
        fold_scaler = fit_scaler(fold_train)
        fold_train  = apply_scaler(fold_train, fold_scaler)
        fold_val    = apply_scaler(fold_val,   fold_scaler)

        X_tr, y_tr   = fold_train[FEATURES], fold_train['label']
        X_val, y_val = fold_val[FEATURES],   fold_val['label']

        model = lgb.LGBMClassifier(**LGBM_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(period=-1),
            ],
        )

        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        auc_scores.append(auc)
        logger.info(
            f'  Fold {fold} | 訓練 {len(fold_train):,} 筆 '
            f'| 驗證 {len(fold_val):,} 筆 '
            f'({val_start.date()} ~ {val_end.date()}) '
            f'| AUC = {auc:.4f}'
        )

    if auc_scores:
        print(f'\nWalk-Forward AUC：{np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}')
        print(f'各折 AUC：{[f"{s:.4f}" for s in auc_scores]}')

    return auc_scores


# ── 最終模型訓練 ──────────────────────────────────────────────
def train_final(df: pd.DataFrame) -> tuple[lgb.LGBMClassifier, dict]:
    """在完整訓練集（2020-2024）訓練，用 2025 做 early stopping"""
    train_df = df[df['date'] <= TRAIN_END].copy()
    val_df   = df[(df['date'] >= VAL_START) & (df['date'] <= VAL_END)].copy()

    logger.info(f'\n── 最終模型訓練 ──────────────────────────')
    logger.info(f'訓練集：{len(train_df):,} 筆（~ {TRAIN_END}）')
    logger.info(f'驗證集：{len(val_df):,} 筆（{VAL_START} ~ {VAL_END}）')
    logger.info(f'正樣本比例 → 訓練：{train_df["label"].mean()*100:.1f}% | 驗證：{val_df["label"].mean()*100:.1f}%')

    # 只從訓練集 fit scaler
    scaler_stats = fit_scaler(train_df)
    train_df = apply_scaler(train_df, scaler_stats)
    val_df   = apply_scaler(val_df,   scaler_stats)

    X_tr, y_tr   = train_df[FEATURES], train_df['label']
    X_val, y_val = val_df[FEATURES],   val_df['label']

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(100, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )

    logger.info(f'最佳迭代次數：{model.best_iteration_}')
    return model, scaler_stats


# ── 評估 ──────────────────────────────────────────────────────
def evaluate(model: lgb.LGBMClassifier, scaler_stats: dict,
             df: pd.DataFrame, name: str, start: str, end: str = None):
    mask = df['date'] >= start
    if end:
        mask &= df['date'] <= end
    eval_df = df[mask].copy()

    if len(eval_df) == 0:
        logger.warning(f'{name}: 無資料')
        return

    eval_df = apply_scaler(eval_df, scaler_stats)
    X, y = eval_df[FEATURES], eval_df['label']

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    auc = roc_auc_score(y, y_prob)

    print(f'\n{"─"*50}')
    print(f'【{name}】  {start} ~ {end or "今日"}  |  樣本 {len(eval_df):,} 筆')
    print(f'AUC-ROC : {auc:.4f}')
    print(classification_report(
        y, y_pred,
        target_names=['不漲 (0)', '漲超3% (1)'],
        digits=3,
    ))
    cm = confusion_matrix(y, y_pred)
    print(f'Confusion Matrix:\n{cm}')
    tn, fp, fn, tp = cm.ravel()
    print(f'  精確率（漲）：{tp/(tp+fp+1e-9):.3f}  召回率（漲）：{tp/(tp+fn+1e-9):.3f}')


def print_feature_importance(model: lgb.LGBMClassifier):
    imp = pd.DataFrame({
        'feature':    FEATURES,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)

    print(f'\n{"─"*50}')
    print('【特徵重要度 Top 18】')
    print(imp.to_string(index=False))


# ── 主程式 ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cv', action='store_true', help='跳過 walk-forward CV')
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 載入與清理
    df = load_dataset()
    df = preprocess(df)
    logger.info(f'最終資料集：{len(df):,} 筆')

    # 2. Walk-forward CV（可跳過）
    if not args.no_cv:
        walk_forward_cv(df)
    else:
        logger.info('（已跳過 Walk-Forward CV）')

    # 3. 訓練最終模型
    model, scaler_stats = train_final(df)

    # 4. 評估
    evaluate(model, scaler_stats, df, '驗證集 2025', VAL_START, VAL_END)
    evaluate(model, scaler_stats, df, '測試集 2026', TEST_START)

    # 5. 特徵重要度
    print_feature_importance(model)

    # 6. 儲存模型 + 正規化參數
    artifact = {
        'model':        model,
        'scaler_stats': scaler_stats,
        'features':     FEATURES,
        'train_end':    TRAIN_END,
        'lgbm_params':  LGBM_PARAMS,
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info(f'\n模型已儲存 → {MODEL_PATH}')
    print(f'\n執行預測範例：')
    print(f'  python -m ml.predict --code 2330')


if __name__ == '__main__':
    main()
