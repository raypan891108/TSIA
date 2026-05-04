"""
TSIA FastAPI 主程式

啟動方式（本機開發）：
  cd /Users/ray/Desktop/test/tsia
  source venv/bin/activate
  uvicorn api.main:app --port 8000

Docker 部署（生產）：
  docker compose up -d api

API 文件（啟動後）：
  http://localhost:8000/docs
"""
import logging
import os
from contextlib import asynccontextmanager

import psycopg2
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.auth import bootstrap_admin, get_current_user, require_admin
from api.db import close_pool, db_conn, init_pool
from api.routers import (
    admin_users_router, auth_router, bot_router, crawler_router, gpt_router,
    ml_router, notify_router, stocks_router, watchlist_router,
)

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s %(name)s — %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_pool(minconn=2, maxconn=10)
    bootstrap_admin()
    logger.info('TSIA API 啟動')

    # 預載最新模型到記憶體，避免第一次預測時的冷啟動延遲
    try:
        from ml.predict import _load_artifact
        _load_artifact(7)
        logger.info('模型 v7 預載完成')
    except FileNotFoundError:
        logger.warning('模型 v7 尚未訓練，跳過預載')
    except Exception as e:
        logger.warning(f'模型預載失敗：{e}')

    yield

    close_pool()
    logger.info('TSIA API 關閉')


app = FastAPI(
    title='TSIA — 台灣股票分析系統',
    description='提供股票資料查詢、每日更新觸發、GPT 分析報告等功能',
    version='2.0.0',
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000').split(',')
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=['GET', 'POST', 'PUT', 'DELETE'],
    allow_headers=['Authorization', 'Content-Type'],
)

app.include_router(auth_router)
app.include_router(admin_users_router)
app.include_router(stocks_router,    dependencies=[Depends(get_current_user)])
app.include_router(crawler_router,   dependencies=[Depends(get_current_user)])
app.include_router(gpt_router,       dependencies=[Depends(get_current_user)])
app.include_router(watchlist_router, dependencies=[Depends(get_current_user)])
app.include_router(ml_router,        dependencies=[Depends(get_current_user)])
# bot webhook 和 notify 不使用 JWT（LINE 平台呼叫 / n8n 內部呼叫）
app.include_router(notify_router,    dependencies=[Depends(get_current_user)])
app.include_router(bot_router)  # 使用 LINE 簽章驗證


@app.get('/', tags=['system'])
async def root():
    return {
        'name': 'TSIA API',
        'version': '2.0.0',
        'docs': '/docs',
        'endpoints': {
            'stocks':    '/api/stocks',
            'crawler':   '/api/crawler',
            'gpt':       '/api/gpt',
            'watchlist': '/api/watchlist',
            'ml':        '/api/ml',
            'notify':    '/api/notify',
            'bot':       '/api/bot/webhook',
        },
    }


@app.get('/health/scheduler', tags=['system'])
async def health_scheduler():
    """查詢各排程任務最近一次執行狀態（過去 24 小時）"""
    import psycopg2.extras
    try:
        with db_conn() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute("""
                    SELECT DISTINCT ON (job_id)
                        job_id, job_name, run_at, status,
                        ROUND(duration_s::numeric, 2) AS duration_s,
                        error_msg
                    FROM scheduler_runs
                    WHERE run_at > NOW() - INTERVAL '24 hours'
                    ORDER BY job_id, run_at DESC
                """)
                rows = [dict(r) for r in cur.fetchall()]
        all_ok = all(r['status'] == 'success' for r in rows)
        return {
            'status': 'ok' if all_ok else ('degraded' if rows else 'no_data'),
            'jobs': rows,
        }
    except Exception as e:
        return {'status': 'error', 'detail': str(e)}


@app.get('/health', tags=['system'])
async def health():
    """健康檢查"""
    try:
        conn = psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=int(os.getenv('POSTGRES_PORT', 5432)),
            dbname=os.getenv('POSTGRES_DB', 'tsia'),
            user=os.getenv('POSTGRES_USER'),
            password=os.getenv('POSTGRES_PASSWORD'),
        )
        conn.close()
        db_status = 'ok'
    except Exception as e:
        db_status = f'error: {e}'

    return {
        'status': 'ok' if db_status == 'ok' else 'degraded',
        'database': db_status,
    }


