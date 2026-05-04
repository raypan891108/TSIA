"""
price_labels 建立與回填模組

流程：
  1. run_create()  — 從 daily_prices 為每筆收盤建立待填紀錄（is_filled=FALSE）
  2. run_fill()    — 找出 T+3 已到期的紀錄，回填高價並計算 label
  3. run_all()     — 依序執行 create → fill（全量使用）
  4. run_date()    — 每日更新用：建立當日紀錄 + 回填到期標籤
"""
import os
import logging
import numpy as np
import pandas as pd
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

LABEL_THRESHOLD = 0.03   # 3% 漲幅門檻


def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 建立待填紀錄 ────────────────────────────────────────────
def run_create(conn=None):
    """
    從 daily_prices 讀取所有 (stock_id, date, close)，
    批次 upsert 至 price_labels（僅建立骨架，標籤尚未填入）。
    """
    close_conn = conn is None
    if conn is None:
        conn = get_conn()

    logger.info('建立 price_labels 待填紀錄...')

    sql_insert = """
        INSERT INTO price_labels (stock_id, date, close_t0, is_filled)
        SELECT stock_id, date, close, FALSE
        FROM daily_prices
        ON CONFLICT (stock_id, date) DO NOTHING;
    """
    with conn.cursor() as cur:
        cur.execute(sql_insert)
        count = cur.rowcount
    conn.commit()

    logger.info(f'新增 {count} 筆待填紀錄')

    if close_conn:
        conn.close()
    return count


# ── 回填標籤 ────────────────────────────────────────────────
def run_fill(conn=None):
    """
    找出 is_filled=FALSE 且 T+3 交易日已有資料的紀錄，
    回填 high_t1/t2/t3、max_return_3d、label。

    使用純 SQL 完成，效能最優。
    """
    close_conn = conn is None
    if conn is None:
        conn = get_conn()

    logger.info('回填 price_labels 標籤...')

    # 針對每筆待填紀錄，用 ROW_NUMBER 找出同一股票在 date 之後
    # 的第 1、2、3 個交易日的 high
    sql_fill = """
        WITH future AS (
            SELECT
                pl.id,
                pl.stock_id,
                pl.date        AS base_date,
                pl.close_t0,
                dp.date        AS future_date,
                dp.high,
                ROW_NUMBER() OVER (
                    PARTITION BY pl.id
                    ORDER BY dp.date ASC
                ) AS rn
            FROM price_labels pl
            JOIN daily_prices dp
                ON dp.stock_id = pl.stock_id
                AND dp.date > pl.date
            WHERE pl.is_filled = FALSE
        ),
        pivoted AS (
            SELECT
                id,
                stock_id,
                base_date,
                close_t0,
                MAX(CASE WHEN rn = 1 THEN high END) AS high_t1,
                MAX(CASE WHEN rn = 2 THEN high END) AS high_t2,
                MAX(CASE WHEN rn = 3 THEN high END) AS high_t3,
                COUNT(*) FILTER (WHERE rn <= 3)      AS days_available
            FROM future
            WHERE rn <= 3
            GROUP BY id, stock_id, base_date, close_t0
        )
        UPDATE price_labels pl
        SET
            high_t1       = p.high_t1,
            high_t2       = p.high_t2,
            high_t3       = p.high_t3,
            max_return_3d = ROUND(
                (GREATEST(p.high_t1, p.high_t2, p.high_t3) / p.close_t0 - 1)::NUMERIC,
                4
            ),
            label = CASE
                WHEN (GREATEST(p.high_t1, p.high_t2, p.high_t3) / p.close_t0 - 1) >= %(threshold)s
                THEN 1 ELSE 0
            END,
            is_filled = TRUE,
            filled_at = NOW()
        FROM pivoted p
        WHERE pl.id = p.id
          AND p.days_available = 3;
    """

    with conn.cursor() as cur:
        cur.execute(sql_fill, {'threshold': LABEL_THRESHOLD})
        count = cur.rowcount
    conn.commit()

    logger.info(f'回填完成，共更新 {count} 筆標籤')

    if close_conn:
        conn.close()
    return count


# ── 全量執行 ────────────────────────────────────────────────
def run_all():
    """全量：建立所有待填紀錄 → 回填所有可計算的標籤"""
    conn = get_conn()
    run_create(conn)
    run_fill(conn)
    conn.close()

    # 印出統計
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*)                              AS 總筆數,
                COUNT(*) FILTER (WHERE is_filled)     AS 已填筆數,
                COUNT(*) FILTER (WHERE NOT is_filled) AS 待填筆數,
                COUNT(*) FILTER (WHERE label = 1)     AS 正樣本,
                COUNT(*) FILTER (WHERE label = 0)     AS 負樣本,
                ROUND(
                    100.0 * COUNT(*) FILTER (WHERE label = 1)
                    / NULLIF(COUNT(*) FILTER (WHERE is_filled), 0),
                    2
                )                                     AS 正樣本比例
            FROM price_labels;
        """)
        row = cur.fetchone()
    conn.close()

    print('\n── price_labels 統計 ─────────────────────')
    print(f'  總筆數      ：{row[0]:,}')
    print(f'  已填（有標籤）：{row[1]:,}')
    print(f'  待填（未來日）：{row[2]:,}')
    print(f'  正樣本（label=1）：{row[3]:,}')
    print(f'  負樣本（label=0）：{row[4]:,}')
    print(f'  正樣本比例   ：{row[5]}%')
    print('──────────────────────────────────────────')


# ── 每日更新 ────────────────────────────────────────────────
def run_date(target_date: date):
    """每日更新：建立當日新紀錄 + 回填到期標籤"""
    conn = get_conn()

    # 建立當日待填紀錄
    sql_insert = """
        INSERT INTO price_labels (stock_id, date, close_t0, is_filled)
        SELECT stock_id, date, close, FALSE
        FROM daily_prices
        WHERE date = %s
        ON CONFLICT (stock_id, date) DO NOTHING;
    """
    with conn.cursor() as cur:
        cur.execute(sql_insert, (target_date,))
        created = cur.rowcount
    conn.commit()
    logger.info(f'[{target_date}] 建立 {created} 筆待填紀錄')

    # 回填到期標籤
    filled = run_fill(conn)
    logger.info(f'[{target_date}] 回填 {filled} 筆標籤')

    conn.close()


if __name__ == '__main__':
    run_all()
