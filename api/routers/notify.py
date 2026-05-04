"""
LINE 推播通知 API

POST /api/notify/daily    — 推播每日日報給管理員
POST /api/notify/test     — 發送測試訊息
GET  /api/notify/status   — 確認 LINE Bot 憑證狀態
"""
import logging
import os
from typing import Optional

import psycopg2.extras
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.db import db_conn
from notify.line_notify import push_daily_report, push_text

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/notify', tags=['notify'])


class TestMessageRequest(BaseModel):
    message: str = '這是 TSIA 測試訊息 📊'


@router.get('/status')
async def notify_status():
    """確認 LINE Bot 憑證是否已設定"""
    token   = os.getenv('LINE_BOT_CHANNEL_ACCESS_TOKEN', '')
    user_id = os.getenv('LINE_BOT_USER_ID', '')
    secret  = os.getenv('LINE_BOT_CHANNEL_SECRET', '')
    return {
        'channel_access_token': '✅ 已設定' if token else '❌ 未設定',
        'user_id':              '✅ 已設定' if user_id else '❌ 未設定',
        'channel_secret':       '✅ 已設定' if secret else '❌ 未設定',
        'ready':                bool(token and user_id),
    }


@router.post('/test')
async def send_test(req: TestMessageRequest = TestMessageRequest()):
    """發送測試訊息給管理員"""
    ok = push_text(req.message)
    if not ok:
        raise HTTPException(status_code=503, detail='推播失敗，請確認 LINE Bot 設定')
    return {'status': 'ok', 'message': req.message}


@router.post('/daily')
async def daily_report(date: Optional[str] = None):
    """
    推播每日日報。
    date: YYYY-MM-DD（不填則取最新交易日）
    n8n 排程每日 14:30 呼叫此端點。
    """
    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if date:
                date_filter = 'AND dp.date = %s'
                params_base = [date]
            else:
                date_filter = """AND dp.date = (
                    SELECT MAX(date) FROM daily_prices WHERE stock_id = s.id
                )"""
                params_base = []

            cur.execute(f"""
                SELECT
                    s.stock_code, s.stock_name,
                    dp.date, dp.close, dp.change_pct,
                    COALESCE(ii.foreign_net, 0) AS foreign_net,
                    COALESCE(ii.trust_net,   0) AS trust_net,
                    gr.summary
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                LEFT JOIN daily_prices dp
                    ON dp.stock_id = s.id {date_filter}
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = s.id AND ii.date = dp.date
                LEFT JOIN gpt_reports gr
                    ON gr.stock_id = s.id AND gr.date = dp.date
                WHERE s.is_active = TRUE
                ORDER BY s.stock_code
            """, params_base)
            rows = [dict(r) for r in cur.fetchall()]

    if not rows:
        raise HTTPException(status_code=404, detail='監控清單為空或無當日資料')

    date_str = str(rows[0]['date']) if rows[0].get('date') else (date or '今日')
    ok = push_daily_report(date_str, rows)
    if not ok:
        raise HTTPException(status_code=503, detail='LINE 推播失敗')

    return {
        'status':    'ok',
        'date':      date_str,
        'sent':      len(rows),
        'stocks':    [r['stock_code'] for r in rows],
    }
