"""
GPT 分析報告 API 端點

POST /api/gpt/report/{stock_code}   — 產生並儲存分析報告
GET  /api/gpt/report/{stock_code}   — 取得最新（或指定日期）報告
GET  /api/gpt/reports               — 列出最近報告清單
"""
import logging
import sys
import os
import time
from collections import defaultdict
from datetime import datetime
from typing import Optional

import psycopg2.extras
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from api.auth import UserInfo, get_current_user

# 每用戶每小時最多 20 次 GPT 產生
_gpt_calls: dict = defaultdict(list)
_GPT_LIMIT = 20
_GPT_WINDOW = 3600

def _check_gpt_rate(user: UserInfo = Depends(get_current_user)) -> UserInfo:
    now = time.time()
    calls = _gpt_calls[user.id]
    _gpt_calls[user.id] = [t for t in calls if now - t < _GPT_WINDOW]
    if len(_gpt_calls[user.id]) >= _GPT_LIMIT:
        raise HTTPException(status_code=429, detail=f'每小時最多產生 {_GPT_LIMIT} 份分析報告，請稍後再試')
    _gpt_calls[user.id].append(now)
    return user

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from gpt.analyzer import analyze, get_saved_report  # noqa: E402

from api.db import db_conn

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/gpt', tags=['gpt'])


class ReportRequest(BaseModel):
    date: Optional[str] = None   # YYYY-MM-DD，預設使用最新交易日


@router.post('/report/{stock_code}')
async def generate_report(
    stock_code: str,
    req: ReportRequest = ReportRequest(),
    _: UserInfo = Depends(_check_gpt_rate),
):
    """呼叫 GPT 分析指定股票，並將報告存入資料庫"""
    target_date = None
    if req.date:
        target_date = datetime.strptime(req.date, '%Y-%m-%d').date()

    try:
        result = analyze(stock_code, target_date=target_date)
        return {
            'status': 'success',
            'stock_code': result['stock_code'],
            'stock_name': result['stock_name'],
            'date': result['date'],
            'summary': result['summary'],
            'report': result['report'],
            'usage': {
                'prompt_tokens': result['prompt_tokens'],
                'completion_tokens': result['completion_tokens'],
                'total_tokens': result['prompt_tokens'] + result['completion_tokens'],
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f'GPT 分析失敗 {stock_code}: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/report/{stock_code}')
async def get_report(
    stock_code: str,
    date: Optional[str] = Query(None, description='YYYY-MM-DD，不填則取最新'),
):
    """取得已儲存的報告"""
    target_date = datetime.strptime(date, '%Y-%m-%d').date() if date else None
    report = get_saved_report(stock_code, target_date)

    if not report:
        raise HTTPException(
            status_code=404,
            detail=f'找不到 {stock_code} 的報告，請先呼叫 POST /api/gpt/report/{stock_code}',
        )

    return {
        'stock_code': report['stock_code'],
        'stock_name': report['stock_name'],
        'date': str(report['date']),
        'model': report['model'],
        'summary': report['summary'],
        'report': report['report'],
        'created_at': str(report['created_at']),
        'usage': {
            'prompt_tokens': report['prompt_tokens'],
            'completion_tokens': report['completion_tokens'],
        },
    }


@router.get('/reports')
async def list_reports(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    stock_code: Optional[str] = None,
    date_from: Optional[str] = Query(None, description='YYYY-MM-DD'),
    date_to: Optional[str] = Query(None, description='YYYY-MM-DD'),
):
    """列出報告清單（支援分頁、股票代號、日期範圍篩選）"""
    conditions: list = []
    params: list = []
    if stock_code:
        conditions.append('s.stock_code = %s')
        params.append(stock_code)
    if date_from:
        conditions.append('gr.date >= %s')
        params.append(date_from)
    if date_to:
        conditions.append('gr.date <= %s')
        params.append(date_to)

    where = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''

    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            # 用 COUNT(*) OVER() 一次查詢同時取總數與資料
            cur.execute(f"""
                SELECT
                    COUNT(*) OVER() AS total_count,
                    gr.date, gr.model, gr.summary, gr.created_at,
                    s.stock_code, s.stock_name
                FROM gpt_reports gr
                JOIN stocks s ON s.id = gr.stock_id
                {where}
                ORDER BY gr.date DESC, gr.created_at DESC
                LIMIT %s OFFSET %s
            """, params + [limit, offset])
            rows = cur.fetchall()

    total = rows[0]['total_count'] if rows else 0

    return {
        'total': total,
        'count': len(rows),
        'reports': [
            {
                'stock_code': r['stock_code'],
                'stock_name': r['stock_name'],
                'date': str(r['date']),
                'model': r['model'],
                'summary': r['summary'],
                'created_at': str(r['created_at']),
            }
            for r in rows
        ],
    }
