"""
TSIA 每日精選 — 批次預測全部股票，列出漲超 3% 機率前 N 名

單次 SQL 查詢所有股票最新指標，比逐支查詢快數十倍。

使用方式：
    python -m ml.top_picks               # 預設 Top 10
    python -m ml.top_picks --top 20
    python -m ml.top_picks --date 2026-04-25
    python -m ml.top_picks --market TWSE
    python -m ml.top_picks --min-score 60  # 只顯示評分 ≥ 60 的
"""
import argparse
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent / 'models' / 'lgbm_baseline.pkl'

FEATURES = [
    'ma5_slope', 'ma20_slope', 'price_to_ma20',
    'rsi14', 'k_value', 'd_value', 'kd_diff',
    'macd', 'macd_signal', 'macd_hist',
    'bb_width', 'bb_position',
    'volume_ratio', 'atr14',
    'foreign_net', 'trust_net', 'dealer_net', 'total_net',
]


def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def load_all_latest(target_date: str = None, market: str = None) -> pd.DataFrame:
    """
    單一 SQL 查詢所有股票最新（或指定日期）的指標快照。
    比逐支查詢快 50~100 倍。
    """
    conn = get_conn()

    market_filter = 'AND s.market = %(market)s' if market else ''
    date_filter = (
        'AND ti.date = %(target_date)s'
        if target_date
        else 'AND ti.date = latest.max_date'
    )

    sql = f"""
        SELECT
            s.stock_code,
            s.stock_name,
            s.market,
            s.industry,
            dp.close::float          AS close,
            dp.change_pct::float     AS change_pct,
            ti.date,
            ti.ma5_slope::float,
            ti.ma20_slope::float,
            ti.price_to_ma20::float,
            ti.rsi14::float,
            ti.macd::float,
            ti.macd_signal::float,
            ti.macd_hist::float,
            ti.bb_width::float,
            ti.bb_position::float,
            ti.k_value::float,
            ti.d_value::float,
            ti.kd_diff::float,
            ti.volume_ratio::float,
            ti.atr14::float,
            COALESCE(ii.foreign_net, 0)::float  AS foreign_net,
            COALESCE(ii.trust_net,   0)::float  AS trust_net,
            COALESCE(ii.dealer_net,  0)::float  AS dealer_net,
            COALESCE(ii.total_net,   0)::float  AS total_net
        FROM technical_indicators ti
        JOIN (
            SELECT stock_id, MAX(date) AS max_date
            FROM technical_indicators
            GROUP BY stock_id
        ) latest ON latest.stock_id = ti.stock_id
        JOIN stocks s ON s.id = ti.stock_id
        JOIN daily_prices dp
            ON dp.stock_id = ti.stock_id AND dp.date = ti.date
        LEFT JOIN institutional_investors ii
            ON ii.stock_id = ti.stock_id AND ii.date = ti.date
        WHERE s.is_active = TRUE
          {market_filter}
          {date_filter}
        ORDER BY s.stock_code
    """

    params = {}
    if target_date:
        params['target_date'] = target_date
    if market:
        params['market'] = market.upper()

    try:
        df = pd.read_sql(sql, conn, params=params if params else None)
    finally:
        conn.close()

    return df


def _apply_scaler(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for col, std in stats.items():
        if col in df.columns:
            df[col] = df[col] / std
    return df


def _prob_to_signal(prob: float) -> str:
    if prob >= 0.60:
        return '★★ 強烈看漲'
    if prob >= 0.55:
        return '★  看漲'
    if prob <= 0.40:
        return '▼  看跌'
    if prob <= 0.45:
        return '▽  偏弱'
    return '—  中性'


def run(top_n: int = 10, target_date: str = None,
        market: str = None, min_score: float = 0.0) -> pd.DataFrame:
    """
    主邏輯：載入所有股票 → 批次預測 → 排序 → 回傳 DataFrame

    Returns:
        DataFrame，欄位：stock_code, stock_name, market, industry,
                         close, change_pct, date, probability, score, signal
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f'模型尚未訓練，請先執行：python -m ml.train'
        )

    # 載入模型與正規化參數
    artifact     = joblib.load(MODEL_PATH)
    model        = artifact['model']
    scaler_stats = artifact['scaler_stats']

    # 單次查詢所有股票
    logger.info(f'載入所有股票最新指標{f"（{target_date}）" if target_date else ""}...')
    df = load_all_latest(target_date, market)
    if df.empty:
        logger.warning('查無符合條件的股票資料')
        return pd.DataFrame()

    data_date = str(df['date'].iloc[0])
    logger.info(f'資料日期：{data_date}  |  股票數：{len(df)}')

    # 前處理：去除特徵缺失列
    valid = df.dropna(subset=FEATURES).copy()
    dropped = len(df) - len(valid)
    if dropped:
        logger.info(f'略過 {dropped} 支（特徵不完整）')

    # 套用正規化
    valid = _apply_scaler(valid, scaler_stats)

    # 批次預測（一次呼叫，最快）
    probs = model.predict_proba(valid[FEATURES])[:, 1]
    valid = valid.copy()
    valid['probability'] = probs
    valid['score']       = (probs * 100).round(1)
    valid['signal']      = valid['probability'].map(_prob_to_signal)

    # 篩選 + 排序
    result = (
        valid[valid['score'] >= min_score]
        .sort_values('probability', ascending=False)
        .head(top_n)
        [['stock_code', 'stock_name', 'market', 'industry',
          'close', 'change_pct', 'date', 'probability', 'score', 'signal']]
        .reset_index(drop=True)
    )

    return result


def print_result(df: pd.DataFrame, top_n: int):
    if df.empty:
        print('無預測結果')
        return

    data_date = str(df['date'].iloc[0])
    print(f'\n{"═"*72}')
    print(f'  TSIA 每日精選 — Top {top_n} 漲幅預測  （資料日期：{data_date}）')
    print(f'{"═"*72}')
    print(f'  {"#":<3} {"代號":<7} {"名稱":<12} {"市場":<5} {"收盤":>7} {"漲跌%":>7} '
          f'{"評分":>6} {"訊號"}')
    print(f'  {"─"*68}')

    for i, row in df.iterrows():
        chg = row['change_pct']
        chg_str = f'{chg:+.2f}%' if chg is not None and not pd.isna(chg) else '  —  '
        print(
            f'  {i+1:<3} '
            f'{row["stock_code"]:<7} '
            f'{str(row["stock_name"])[:10]:<12} '
            f'{row["market"]:<5} '
            f'{row["close"]:>7.1f} '
            f'{chg_str:>7} '
            f'{row["score"]:>5.1f}分  '
            f'{row["signal"]}'
        )

    print(f'{"═"*72}\n')
    print(f'  預測目標：3 日內最高價漲幅超過 3%')
    print(f'  模型：LightGBM Baseline  |  評分 50 = 隨機基準，建議參考 55+')
    print(f'{"─"*72}\n')


def main():
    parser = argparse.ArgumentParser(description='TSIA 每日精選預測')
    parser.add_argument('--top',       type=int,   default=10,   help='顯示前 N 名（預設 10）')
    parser.add_argument('--date',      type=str,   default=None, help='指定日期 YYYY-MM-DD')
    parser.add_argument('--market',    type=str,   default=None, help='TWSE 或 OTC')
    parser.add_argument('--min-score', type=float, default=0.0,  help='最低評分門檻（0-100）')
    args = parser.parse_args()

    result = run(
        top_n=args.top,
        target_date=args.date,
        market=args.market,
        min_score=args.min_score,
    )
    print_result(result, args.top)


if __name__ == '__main__':
    main()
