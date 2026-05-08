"""
股票資料查詢 API 端點

GET /api/stocks                    — 列出所有股票
GET /api/stocks/{stock_code}       — 取得個股基本資料 + 最新快照
GET /api/stocks/{stock_code}/prices — 歷史股價
GET /api/stocks/{stock_code}/indicators — 最新技術指標
GET /api/stocks/{stock_code}/institutional — 最近法人資料
GET /api/stocks/{stock_code}/news  — 近期新聞
"""
from typing import Optional

import psycopg2.extras
from fastapi import APIRouter, HTTPException, Query

from api.db import db_conn

router = APIRouter(prefix='/api/stocks', tags=['stocks'])


@router.get('')
async def list_stocks(
    q: Optional[str] = Query(None, description='代號或名稱關鍵字'),
    market: Optional[str] = Query(None, description='TWSE / OTC'),
    industry: Optional[str] = Query(None, description='產業別關鍵字'),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """列出股票清單（支援代號/名稱搜尋、市場/產業篩選）"""
    conditions = ['is_active = TRUE']
    params: list = []
    if q:
        conditions.append('(stock_code ILIKE %s OR stock_name ILIKE %s)')
        params.extend([f'%{q}%', f'%{q}%'])
    if market:
        conditions.append('market = %s')
        params.append(market.upper())
    if industry:
        conditions.append('industry ILIKE %s')
        params.append(f'%{industry}%')

    where = ' AND '.join(conditions)

    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(f"""
                SELECT
                    COUNT(*) OVER() AS total_count,
                    stock_code, stock_name, market, industry, listing_date
                FROM stocks
                WHERE {where}
                ORDER BY market, stock_code
                LIMIT %s OFFSET %s
            """, params + [limit, offset])
            rows = cur.fetchall()

    total = rows[0]['total_count'] if rows else 0
    return {
        'total': total,
        'limit': limit,
        'offset': offset,
        'stocks': [{k: v for k, v in dict(r).items() if k != 'total_count'} for r in rows],
    }


@router.get('/industries')
async def list_industries():
    """列出所有產業別（不重複）"""
    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT industry FROM stocks
                WHERE is_active = TRUE AND industry IS NOT NULL
                ORDER BY industry
            """)
            rows = cur.fetchall()
    return {'industries': [r[0] for r in rows]}


@router.get('/{stock_code}')
async def get_stock(stock_code: str):
    """取得個股基本資料 + 最新一日快照"""
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT id, stock_code, stock_name, market, industry, listing_date, is_active
                FROM stocks WHERE stock_code = %s
            """, (stock_code,))
            stock = cur.fetchone()
            if not stock:
                raise HTTPException(status_code=404, detail=f'股票 {stock_code} 不存在')

            stock_id = stock['id']

            cur.execute("""
                SELECT date, open, high, low, close, volume, change, change_pct
                FROM daily_prices
                WHERE stock_id = %s ORDER BY date DESC LIMIT 1
            """, (stock_id,))
            latest_price = cur.fetchone()

            cur.execute("""
                SELECT date, ma5, ma20, ma60, rsi14,
                       macd, macd_signal, macd_hist,
                       k_value, d_value, bb_position, volume_ratio
                FROM technical_indicators
                WHERE stock_id = %s ORDER BY date DESC LIMIT 1
            """, (stock_id,))
            latest_ti = cur.fetchone()

            cur.execute("""
                SELECT date, foreign_net, trust_net, dealer_net, total_net
                FROM institutional_investors
                WHERE stock_id = %s ORDER BY date DESC LIMIT 1
            """, (stock_id,))
            latest_inst = cur.fetchone()

    return {
        'stock': dict(stock),
        'latest_price': dict(latest_price) if latest_price else None,
        'latest_indicators': dict(latest_ti) if latest_ti else None,
        'latest_institutional': dict(latest_inst) if latest_inst else None,
    }


@router.get('/{stock_code}/prices')
async def get_prices(
    stock_code: str,
    limit: int = Query(60, ge=1, le=2000),
    start_date: Optional[str] = Query(None, description='YYYY-MM-DD'),
    end_date: Optional[str] = Query(None, description='YYYY-MM-DD'),
):
    """取得歷史股價"""
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute('SELECT id FROM stocks WHERE stock_code = %s', (stock_code,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f'股票 {stock_code} 不存在')

            conditions = ['stock_id = %s']
            params: list = [row['id']]
            if start_date:
                conditions.append('date >= %s')
                params.append(start_date)
            if end_date:
                conditions.append('date <= %s')
                params.append(end_date)

            where = ' AND '.join(conditions)
            cur.execute(f"""
                SELECT date, open, high, low, close, volume, change, change_pct
                FROM daily_prices
                WHERE {where}
                ORDER BY date DESC
                LIMIT %s
            """, params + [limit])
            rows = cur.fetchall()

    return {
        'stock_code': stock_code,
        'count': len(rows),
        'prices': [dict(r) for r in rows],
    }


@router.get('/{stock_code}/indicators')
async def get_indicators(stock_code: str, limit: int = Query(20, ge=1, le=2000)):
    """取得技術指標歷史"""
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute('SELECT id FROM stocks WHERE stock_code = %s', (stock_code,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f'股票 {stock_code} 不存在')

            cur.execute("""
                SELECT *
                FROM technical_indicators
                WHERE stock_id = %s
                ORDER BY date DESC
                LIMIT %s
            """, (row['id'], limit))
            rows = cur.fetchall()

    return {
        'stock_code': stock_code,
        'count': len(rows),
        'indicators': [dict(r) for r in rows],
    }


@router.get('/{stock_code}/news')
async def get_news(stock_code: str, limit: int = Query(20, ge=1, le=100)):
    """取得個股近期新聞（按日期 + 入庫時間倒序，最多 100 則）"""
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute('SELECT id FROM stocks WHERE stock_code = %s', (stock_code,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f'股票 {stock_code} 不存在')

            cur.execute("""
                SELECT date, title, source, url, created_at
                FROM news_articles
                WHERE stock_id = %s
                ORDER BY date DESC, created_at DESC
                LIMIT %s
            """, (row['id'], limit))
            rows = cur.fetchall()

    return {
        'stock_code': stock_code,
        'count': len(rows),
        'news': [dict(r) for r in rows],
    }


@router.get('/{stock_code}/institutional')
async def get_institutional(stock_code: str, limit: int = Query(20, ge=1, le=250)):
    """取得三大法人歷史"""
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute('SELECT id FROM stocks WHERE stock_code = %s', (stock_code,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f'股票 {stock_code} 不存在')

            cur.execute("""
                SELECT date, foreign_buy, foreign_sell, foreign_net,
                       trust_buy, trust_sell, trust_net,
                       dealer_buy, dealer_sell, dealer_net, total_net
                FROM institutional_investors
                WHERE stock_id = %s
                ORDER BY date DESC
                LIMIT %s
            """, (row['id'], limit))
            rows = cur.fetchall()

    return {
        'stock_code': stock_code,
        'count': len(rows),
        'institutional': [dict(r) for r in rows],
    }
