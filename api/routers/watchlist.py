"""
監控清單 API

GET    /api/watchlist              — 列出清單（含最新股價快照）
GET    /api/watchlist/chart-data   — 取所有清單股票 30 日收盤 + MA5/MA20
POST   /api/watchlist              — 新增股票
DELETE /api/watchlist/{stock_code} — 移除股票
"""
import psycopg2.extras
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from api.db import db_conn

router = APIRouter(prefix='/api/watchlist', tags=['watchlist'])


class AddRequest(BaseModel):
    stock_code: str
    note: Optional[str] = None


@router.get('')
async def list_watchlist():
    """列出監控清單，附帶最新收盤價與漲跌幅"""
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    s.stock_code, s.stock_name, s.market, s.industry,
                    w.note, w.added_at,
                    dp.close, dp.change_pct, dp.date AS price_date
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                LEFT JOIN LATERAL (
                    SELECT close, change_pct, date
                    FROM daily_prices
                    WHERE stock_id = w.stock_id
                    ORDER BY date DESC
                    LIMIT 1
                ) dp ON TRUE
                ORDER BY w.added_at ASC
            """)
            rows = cur.fetchall()

    return {
        'count': len(rows),
        'stocks': [dict(r) for r in rows],
    }


@router.get('/chart-data')
async def watchlist_chart_data():
    """
    回傳監控清單所有股票最近 30 個交易日的收盤價 + MA5 + MA20。
    格式：{ "2330": [{"date": "...", "close": 580.0, "ma5": 576.2, "ma20": 562.5}, ...] }
    """
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            # 取每支股票最近 35 筆（多 5 筆緩衝給 MA 計算）
            cur.execute("""
                SELECT s.stock_code, dp.date, dp.close::float AS close
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                JOIN LATERAL (
                    SELECT date, close
                    FROM daily_prices
                    WHERE stock_id = w.stock_id
                      AND close IS NOT NULL
                    ORDER BY date DESC
                    LIMIT 35
                ) dp ON TRUE
                ORDER BY s.stock_code, dp.date ASC
            """)
            rows = cur.fetchall()

    # 依 stock_code 分組，計算 MA5 / MA20，取最後 30 筆
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for r in rows:
        groups[r['stock_code']].append({'date': str(r['date']), 'close': r['close']})

    result = {}
    for code, points in groups.items():
        closes = [p['close'] for p in points]
        ma5  = _rolling_mean(closes, 5)
        ma20 = _rolling_mean(closes, 20)
        series = [
            {
                'date':  p['date'],
                'close': round(p['close'], 2),
                'ma5':   round(ma5[i], 2),
                'ma20':  round(ma20[i], 2),
            }
            for i, p in enumerate(points)
        ]
        result[code] = series[-30:]  # 只回傳最近 30 筆

    return result


def _rolling_mean(values: list, window: int) -> list:
    result = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        subset = values[start:i + 1]
        result.append(sum(subset) / len(subset))
    return result


@router.post('')
async def add_to_watchlist(req: AddRequest):
    """新增股票至監控清單"""
    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT id, stock_name FROM stocks WHERE stock_code = %s AND is_active = TRUE',
                        (req.stock_code,))
            stock = cur.fetchone()
            if not stock:
                raise HTTPException(status_code=404, detail=f'股票 {req.stock_code} 不存在或未啟用')

            stock_id, stock_name = stock

            try:
                cur.execute(
                    'INSERT INTO watchlist (stock_id, note) VALUES (%s, %s)',
                    (stock_id, req.note)
                )
            except psycopg2.errors.UniqueViolation:
                raise HTTPException(status_code=409, detail=f'{req.stock_code} {stock_name} 已在監控清單中')

        conn.commit()

    return {'message': f'{req.stock_code} {stock_name} 已加入監控清單'}


@router.delete('/{stock_code}')
async def remove_from_watchlist(stock_code: str):
    """從監控清單移除股票"""
    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                DELETE FROM watchlist
                WHERE stock_id = (SELECT id FROM stocks WHERE stock_code = %s)
                RETURNING stock_id
            """, (stock_code,))
            deleted = cur.fetchone()
            if not deleted:
                raise HTTPException(status_code=404, detail=f'{stock_code} 不在監控清單中')
        conn.commit()

    return {'message': f'{stock_code} 已從監控清單移除'}
