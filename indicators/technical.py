"""
技術指標計算模組
從 daily_prices 讀取 OHLCV，計算各項技術指標後寫入 technical_indicators。
"""
import os
import logging
import numpy as np
import pandas as pd
import pandas_ta as ta
import psycopg2
import psycopg2.extras
from datetime import date
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

# MA 斜率計算天數
SLOPE_WINDOW = 5


def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def load_prices(conn, stock_id: int) -> pd.DataFrame:
    """讀取單一股票所有歷史股價，回傳 DataFrame（按日期升冪）"""
    sql = """
        SELECT date, open, high, low, close, volume
        FROM daily_prices
        WHERE stock_id = %s
        ORDER BY date ASC
    """
    df = pd.read_sql(sql, conn, params=(stock_id,), parse_dates=['date'])
    df = df.set_index('date')
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)
    df['volume'] = df['volume'].astype(float)
    return df


def calc_slope(series: pd.Series, window: int = SLOPE_WINDOW) -> pd.Series:
    """計算移動斜率（線性回歸斜率，正規化為當前值的百分比）"""
    def _slope(arr):
        if arr.isna().any():
            return np.nan
        x = np.arange(len(arr), dtype=float)
        slope = np.polyfit(x, arr.values, 1)[0]
        return round(slope / arr.iloc[-1] * 100, 4) if arr.iloc[-1] != 0 else np.nan
    return series.rolling(window).apply(_slope, raw=False)


def calculate(df: pd.DataFrame) -> pd.DataFrame:
    """計算所有技術指標，回傳含指標欄位的 DataFrame"""

    # ── 移動平均 ──────────────────────────────────────────────
    df['ma5']  = ta.sma(df['close'], length=5)
    df['ma10'] = ta.sma(df['close'], length=10)
    df['ma20'] = ta.sma(df['close'], length=20)
    df['ma60'] = ta.sma(df['close'], length=60)

    df['ma5_slope']     = calc_slope(df['ma5'])
    df['ma20_slope']    = calc_slope(df['ma20'])
    df['price_to_ma20'] = (df['close'] / df['ma20']).round(4)

    # ── RSI ───────────────────────────────────────────────────
    df['rsi14'] = ta.rsi(df['close'], length=14)

    # ── MACD ──────────────────────────────────────────────────
    macd = ta.macd(df['close'], fast=12, slow=26, signal=9)
    if macd is not None and not macd.empty:
        df['macd']        = macd.iloc[:, 0]   # MACD_12_26_9
        df['macd_signal'] = macd.iloc[:, 2]   # MACDs_12_26_9
        df['macd_hist']   = macd.iloc[:, 1]   # MACDh_12_26_9
    else:
        df['macd'] = df['macd_signal'] = df['macd_hist'] = np.nan

    # ── 布林通道 ──────────────────────────────────────────────
    bb = ta.bbands(df['close'], length=20, std=2)
    if bb is not None and not bb.empty:
        df['bb_upper'] = bb.iloc[:, 0]   # BBU
        df['bb_mid']   = bb.iloc[:, 1]   # BBM
        df['bb_lower'] = bb.iloc[:, 2]   # BBL
        bb_range = df['bb_upper'] - df['bb_lower']
        df['bb_width']    = (bb_range / df['bb_mid']).round(4)
        df['bb_position'] = ((df['close'] - df['bb_lower']) / bb_range).round(4)
    else:
        df['bb_upper'] = df['bb_mid'] = df['bb_lower'] = np.nan
        df['bb_width'] = df['bb_position'] = np.nan

    # ── KD ────────────────────────────────────────────────────
    stoch = ta.stoch(df['high'], df['low'], df['close'], k=9, d=3, smooth_k=3)
    if stoch is not None and not stoch.empty:
        df['k_value'] = stoch.iloc[:, 0]   # STOCHk
        df['d_value'] = stoch.iloc[:, 1]   # STOCHd
        df['kd_diff'] = (df['k_value'] - df['d_value']).round(2)
    else:
        df['k_value'] = df['d_value'] = df['kd_diff'] = np.nan

    # ── 量能 ──────────────────────────────────────────────────
    df['volume_ma5']  = ta.sma(df['volume'], length=5)
    df['volume_ratio'] = (df['volume'] / df['volume_ma5']).round(4)

    # ── ATR ───────────────────────────────────────────────────
    df['atr14'] = ta.atr(df['high'], df['low'], df['close'], length=14)

    return df


def round_val(v):
    """將 NaN 轉為 None，數值四捨五入至小數第 4 位"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), 4)


def save_indicators(conn, stock_id: int, df: pd.DataFrame) -> int:
    """將計算結果批次 upsert 至 technical_indicators"""
    cols = [
        'ma5', 'ma10', 'ma20', 'ma60',
        'ma5_slope', 'ma20_slope', 'price_to_ma20',
        'rsi14',
        'macd', 'macd_signal', 'macd_hist',
        'bb_upper', 'bb_mid', 'bb_lower', 'bb_width', 'bb_position',
        'k_value', 'd_value', 'kd_diff',
        'volume_ma5', 'volume_ratio',
        'atr14',
    ]

    records = []
    for idx, row in df.iterrows():
        rec = {'stock_id': stock_id, 'date': idx.date()}
        for c in cols:
            rec[c] = round_val(row.get(c))
        records.append(rec)

    if not records:
        return 0

    col_list   = ', '.join(cols)
    val_list   = ', '.join(f'%({c})s' for c in cols)
    update_set = ', '.join(f'{c} = EXCLUDED.{c}' for c in cols)

    sql = f"""
        INSERT INTO technical_indicators (stock_id, date, {col_list})
        VALUES (%(stock_id)s, %(date)s, {val_list})
        ON CONFLICT (stock_id, date) DO UPDATE SET {update_set};
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, records, page_size=500)
    conn.commit()
    return len(records)


def run_all():
    """計算所有股票的技術指標（全量）"""
    conn = get_conn()

    with conn.cursor() as cur:
        cur.execute("SELECT id, stock_code, stock_name FROM stocks WHERE is_active = TRUE ORDER BY id")
        stocks = cur.fetchall()

    total = len(stocks)
    logger.info(f'開始計算技術指標，共 {total} 支股票')

    for i, (stock_id, code, name) in enumerate(stocks, 1):
        try:
            df = load_prices(conn, stock_id)
            if len(df) < 60:
                logger.warning(f'[{i}/{total}] {code} {name} 資料不足 60 筆，跳過')
                continue

            df = calculate(df)
            n = save_indicators(conn, stock_id, df)
            logger.info(f'[{i}/{total}] {code} {name} 寫入 {n} 筆')

        except Exception as e:
            logger.error(f'[{i}/{total}] {code} {name} 計算失敗：{e}')
            conn.rollback()

    conn.close()
    logger.info('技術指標計算完成！')


def run_single(stock_id: int):
    """計算單一股票的技術指標"""
    conn = get_conn()
    df = load_prices(conn, stock_id)
    df = calculate(df)
    n = save_indicators(conn, stock_id, df)
    conn.close()
    logger.info(f'stock_id={stock_id} 寫入 {n} 筆')
    return n


def run_date(target_date: date):
    """計算指定日期所有股票的技術指標（當日更新用）"""
    conn = get_conn()

    with conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT s.id, s.stock_code, s.stock_name
            FROM daily_prices dp
            JOIN stocks s ON s.id = dp.stock_id
            WHERE dp.date = %s AND s.is_active = TRUE
        """, (target_date,))
        stocks = cur.fetchall()

    logger.info(f'計算 {target_date} 技術指標，共 {len(stocks)} 支股票')

    for stock_id, code, name in stocks:
        try:
            df = load_prices(conn, stock_id)
            if len(df) < 60:
                continue
            df = calculate(df)
            # 只寫入目標日期那一列
            df_day = df.loc[df.index.date == target_date]
            if df_day.empty:
                continue
            save_indicators(conn, stock_id, df_day)
        except Exception as e:
            logger.error(f'{code} 計算失敗：{e}')
            conn.rollback()

    conn.close()


if __name__ == '__main__':
    run_all()
