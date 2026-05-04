"""
爬蟲相關 API 端點

POST /api/crawler/daily    — 執行當日完整爬蟲流程
POST /api/crawler/backfill — 背景補抓歷史資料
POST /api/crawler/stocks   — 更新股票清單
GET  /api/crawler/status   — 查詢最後更新狀態
"""
import os
import asyncio
import logging
from datetime import date, datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/crawler', tags=['crawler'])

# 記錄最後執行狀態（in-memory，重啟後清空）
_last_status: dict = {
    'last_run': None,
    'last_date': None,
    'results': {},
    'errors': [],
    'running': False,
}


# ── Request / Response 模型 ────────────────────────────────
class DailyRequest(BaseModel):
    date: Optional[str] = None   # YYYY-MM-DD，預設今日


class BackfillRequest(BaseModel):
    start_date: str              # YYYY-MM-DD
    end_date: Optional[str] = None


# ── 背景任務實作 ─────────────────────────────────────────
def _run_daily(target_date: date):
    """完整每日更新流程（在背景執行）"""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

    from crawler import TwseCrawler, OtcCrawler
    from indicators.technical import run_date as run_technical_date
    from indicators.price_labels import run_date as run_labels_date

    _last_status['running'] = True
    _last_status['errors'] = []
    results = {}

    try:
        twse = TwseCrawler()
        otc = OtcCrawler()

        # 股價
        n = twse.fetch_prices(target_date)
        results['twse_prices'] = n
        if n > 0:
            results['otc_prices'] = otc.fetch_prices(target_date)
        else:
            results['otc_prices'] = 0

        # 法人
        n = twse.fetch_institutional(target_date)
        results['twse_institutional'] = n
        if n > 0:
            results['otc_institutional'] = otc.fetch_institutional(target_date)
        else:
            results['otc_institutional'] = 0

        # 技術指標
        if results['twse_prices'] > 0 or results['otc_prices'] > 0:
            run_technical_date(target_date)
            results['indicators'] = 'done'

            # price_labels
            run_labels_date(target_date)
            results['labels'] = 'done'
        else:
            results['indicators'] = 'skipped (holiday)'
            results['labels'] = 'skipped (holiday)'

        _last_status['results'] = results
        _last_status['last_date'] = str(target_date)

    except Exception as e:
        logger.error(f'每日更新失敗：{e}')
        _last_status['errors'].append(str(e))

    finally:
        _last_status['running'] = False
        _last_status['last_run'] = datetime.now().isoformat()


def _run_backfill(start_date: date, end_date: date):
    """歷史補抓（在背景執行，呼叫 backfill.py 邏輯）"""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

    from datetime import timedelta
    from crawler import TwseCrawler, OtcCrawler

    _last_status['running'] = True
    _last_status['errors'] = []

    try:
        twse = TwseCrawler()
        otc = OtcCrawler()
        d = start_date
        total_written = 0

        while d <= end_date:
            if d.weekday() >= 5:
                d += timedelta(days=1)
                continue

            n = twse.fetch_prices(d)
            if n > 0:
                total_written += n
                total_written += otc.fetch_prices(d)
                total_written += twse.fetch_institutional(d)
                total_written += otc.fetch_institutional(d)

            d += timedelta(days=1)

        _last_status['results'] = {
            'backfill_written': total_written,
            'start_date': str(start_date),
            'end_date': str(end_date),
        }

    except Exception as e:
        logger.error(f'補抓失敗：{e}')
        _last_status['errors'].append(str(e))

    finally:
        _last_status['running'] = False
        _last_status['last_run'] = datetime.now().isoformat()


# ── API 端點 ──────────────────────────────────────────────
@router.post('/daily')
async def daily_update(req: DailyRequest, background_tasks: BackgroundTasks):
    """執行當日完整爬蟲 + 指標計算流程"""
    if _last_status['running']:
        raise HTTPException(status_code=409, detail='目前有任務正在執行中，請稍後再試')

    if req.date:
        target_date = datetime.strptime(req.date, '%Y-%m-%d').date()
    else:
        target_date = date.today()

    background_tasks.add_task(_run_daily, target_date)

    return {
        'status': 'started',
        'message': f'每日更新已開始執行：{target_date}',
        'date': str(target_date),
    }


@router.post('/backfill')
async def backfill(req: BackfillRequest, background_tasks: BackgroundTasks):
    """補抓歷史資料（背景執行）"""
    if _last_status['running']:
        raise HTTPException(status_code=409, detail='目前有任務正在執行中，請稍後再試')

    start = datetime.strptime(req.start_date, '%Y-%m-%d').date()
    end = datetime.strptime(req.end_date, '%Y-%m-%d').date() if req.end_date else date.today()

    background_tasks.add_task(_run_backfill, start, end)

    return {
        'status': 'started',
        'message': '補抓任務已在背景執行',
        'start_date': str(start),
        'end_date': str(end),
    }


@router.post('/stocks')
async def update_stocks():
    """更新股票清單（同步執行）"""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    from db.seed_stocks import run as seed_run

    try:
        counts = seed_run()
        return {'status': 'success', 'message': '股票清單已更新', 'counts': counts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/status')
async def get_status():
    """查詢最後爬取狀態"""
    return {
        'running': _last_status['running'],
        'last_run': _last_status['last_run'],
        'last_date': _last_status['last_date'],
        'results': _last_status['results'],
        'errors': _last_status['errors'],
    }
