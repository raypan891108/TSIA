"""
APScheduler 排程器

排程一覽（台北時間）：
  週一至五 14:30  — 每日主流程：爬蟲（股價）→ 指標計算
  週一至五 15:30  — 爬蟲完成確認；外資台指期未平倉（TAIFEX）
  週一至五 16:00  — 新聞情緒評分（GPT，監控清單）
  週一至五 17:00  — 三大法人補抓 → GPT 分析監控清單 → LINE 日報推播
  週一至五 17:30  — 存儲 V5/V6/V7 每日預測記錄
  週一至五 18:30  — 驗證 3 日前預測 + 退化偵測（CRITICAL → 自動觸發重訓）
  每月第一個工作日 09:00 — 更新股票清單
  每月 10 日 10:00 — 月營收爬取（MOPS）
  每週五 18:00    — 籌碼集中度（TDCC）

互斥保護：
  _daily_update_done（threading.Event）確保 job_afternoon_push 在
  job_daily_update 完成後才執行，避免同時寫入資料庫。
"""
import functools
import logging
import os
import sys
import threading
import time
from datetime import date

import psycopg2
import psycopg2.extras
import pytz
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, EVENT_JOB_SUBMITTED
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv

from gpt.analyzer import analyze
from notify.line_notify import push_daily_report, push_text

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

TAIPEI_TZ = pytz.timezone('Asia/Taipei')
logger = logging.getLogger(__name__)

_job_start: dict = {}  # job_id → 開始時間（time.time()）

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ── 重試裝飾器 ───────────────────────────────────────────────
def with_retry(max_retries: int = 2, delay: int = 60):
    """排程任務重試裝飾器：失敗後等待 delay 秒再重試，所有嘗試失敗才拋出例外。"""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    if attempt < max_retries:
                        wait = delay * (2 ** attempt)
                        logger.warning(
                            f'[retry] {fn.__name__} 第 {attempt + 1} 次失敗，{wait}s 後重試：{e}'
                        )
                        time.sleep(wait)
                    else:
                        logger.error(f'[retry] {fn.__name__} 所有 {max_retries + 1} 次嘗試均失敗：{e}')
                        raise
        return wrapper
    return decorator


def _log_run(job_id: str, status: str, duration_s: float | None, error_msg: str | None) -> None:
    """將排程任務執行結果寫入 scheduler_runs 表。"""
    try:
        conn = _get_conn()
        with conn.cursor() as cur:
            cur.execute(
                'INSERT INTO scheduler_runs (job_id, status, duration_s, error_msg)'
                ' VALUES (%s, %s, %s, %s)',
                (job_id, status, duration_s, error_msg),
            )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f'[scheduler_runs] 寫入失敗：{e}')


def _on_job_submitted(event) -> None:
    _job_start[event.job_id] = time.time()


def _on_job_executed(event) -> None:
    duration = time.time() - _job_start.pop(event.job_id, time.time())
    _log_run(event.job_id, 'success', round(duration, 2), None)


def _on_job_error(event) -> None:
    """APScheduler 錯誤事件監聽：任務拋出未捕捉例外時寫 DB 並發送 LINE 告警。"""
    duration = time.time() - _job_start.pop(event.job_id, time.time())
    _log_run(event.job_id, 'failure', round(duration, 2), str(event.exception))
    msg = f'[TSIA 排程告警] ❌ {event.job_id} 執行失敗\n錯誤：{event.exception}'
    logger.error(f'[排程] 任務錯誤事件：{event.job_id} — {event.exception}')
    try:
        push_text(msg)
    except Exception as e:
        logger.error(f'[排程] 告警推播失敗：{e}')


# 排程互斥鎖：job_daily_update 執行時清除此 Event；
# job_afternoon_push 等待它被 set 後才繼續，避免兩者同時寫入 DB。
_daily_update_done = threading.Event()
_daily_update_done.set()  # 初始狀態：「已完成（未執行中）」


# ── DB 連線 ───────────────────────────────────────────────────
def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── Job 1：每日主流程（14:30）─────────────────────────────────
def job_daily_update():
    """爬蟲（股價）→ 指標計算。三大法人 17:00 後才發布，LINE 推播移至 job_afternoon_push。"""
    from api.routers.crawler import _last_status, _run_daily

    today = date.today()
    logger.info(f'[排程] 每日更新開始：{today}')

    if _last_status['running']:
        logger.warning('[排程] 爬蟲已在執行中，跳過本次排程')
        return

    _daily_update_done.clear()  # 標記「執行中」
    try:
        _run_daily(today)

        waited = 0
        while _last_status.get('running') and waited < 1800:
            time.sleep(15)
            waited += 15

        if _last_status.get('errors'):
            logger.error(f'[排程] 爬蟲完成但有錯誤：{_last_status["errors"]}')
        else:
            logger.info(f'[排程] 每日股價爬蟲完成：{today}')
    finally:
        _daily_update_done.set()  # 標記「已完成」，解除 job_afternoon_push 等待


# ── Job 8：下午推播（17:00）— 補抓法人 + GPT + LINE ──────────
def job_afternoon_push():
    """
    17:00 補抓當日三大法人（TWSE 約 16:30 發布）→ 重跑 GPT → 推播 LINE 日報。
    確保 LINE 訊息裡的外資/投信是當日最新資料。
    """
    from crawler.twse import TwseCrawler
    from crawler.otc import OtcCrawler

    today = date.today()

    # 等待 job_daily_update 完成（最多等 30 分鐘）
    if not _daily_update_done.is_set():
        logger.info('[排程] 等待每日更新完成（最多 30 分鐘）...')
        if not _daily_update_done.wait(timeout=1800):
            logger.warning('[排程] 每日更新等待超時，繼續執行下午推播')
    logger.info(f'[排程] 下午推播：補抓三大法人 {today}')

    # Step 1：補抓當日三大法人
    try:
        n_twse = TwseCrawler().fetch_institutional(today)
        n_otc  = OtcCrawler().fetch_institutional(today)
        logger.info(f'[排程] 三大法人補抓完成：上市 {n_twse} 筆，上櫃 {n_otc} 筆')
    except Exception as e:
        logger.error(f'[排程] 三大法人補抓失敗：{e}')

    # Step 2：讀取監控清單
    try:
        conn = _get_conn()
        with conn.cursor() as cur:
            cur.execute("""
                SELECT s.stock_code
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                WHERE s.is_active = TRUE
                ORDER BY w.added_at
            """)
            watchlist = [r[0] for r in cur.fetchall()]
        conn.close()
    except Exception as e:
        logger.error(f'[排程] 讀取監控清單失敗：{e}')
        return

    if not watchlist:
        logger.info('[排程] 監控清單為空，跳過 GPT 分析')
        return

    logger.info(f'[排程] 監控清單 {len(watchlist)} 支，開始 GPT 分析')

    # Step 3：逐一 GPT 分析
    gpt_results: list[dict] = []
    success, failed = 0, []
    for code in watchlist:
        try:
            result = analyze(code, target_date=today)
            logger.info(f'[排程] GPT 完成：{code} {result.get("stock_name", "")}')
            gpt_results.append(result)
            success += 1
        except Exception as e:
            logger.error(f'[排程] GPT 失敗：{code} — {e}')
            failed.append(code)

    logger.info(
        f'[排程] GPT 完成 {success}/{len(watchlist)}'
        + (f'，失敗：{failed}' if failed else '')
    )

    # Step 4：讀取最新股價 + 法人（此時應已有今日法人資料），推播 LINE
    try:
        conn = _get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s.stock_code,
                       p.close, p.change_pct,
                       i.foreign_net, i.trust_net
                FROM stocks s
                LEFT JOIN LATERAL (
                    SELECT close, change_pct FROM daily_prices
                    WHERE stock_id = s.id ORDER BY date DESC LIMIT 1
                ) p ON TRUE
                LEFT JOIN LATERAL (
                    SELECT foreign_net, trust_net FROM institutional_investors
                    WHERE stock_id = s.id AND date = %s LIMIT 1
                ) i ON TRUE
                WHERE s.stock_code = ANY(%s)
            """, (today, [r['stock_code'] for r in gpt_results]))
            price_map = {row['stock_code']: dict(row) for row in cur.fetchall()}
        conn.close()

        stock_rows = []
        for r in gpt_results:
            code = r['stock_code']
            row = {**price_map.get(code, {}), **r}
            stock_rows.append(row)

        ok = push_daily_report(str(today), stock_rows)
        if ok:
            logger.info('[排程] LINE 日報推播成功')
        else:
            logger.warning('[排程] LINE 日報推播失敗')
    except Exception as e:
        logger.error(f'[排程] LINE 推播過程發生錯誤：{e}')


# ── Job 2：爬蟲完成確認 ──────────────────────────────────────
def job_check_crawler():
    """15:30 確認當日爬蟲是否完成，異常記錄警告"""
    from api.routers.crawler import _last_status

    today = str(date.today())
    last_date = _last_status.get('last_date')
    errors = _last_status.get('errors', [])

    if last_date != today:
        logger.warning(f'[排程] ⚠️ 爬蟲未完成！last_date={last_date}，今日={today}')
    elif errors:
        logger.warning(f'[排程] ⚠️ 爬蟲有錯誤：{errors}')
    else:
        logger.info(f'[排程] ✅ 爬蟲確認正常，last_date={last_date}')


# ── Job 3：月度股票清單更新 ───────────────────────────────────
def job_update_stocks():
    """每月第一個工作日 09:00 更新股票清單"""
    today = date.today()
    if today.weekday() >= 5 or today.day > 7:
        return

    logger.info('[排程] 月度股票清單更新開始')
    try:
        from db.seed_stocks import run as seed_run  # noqa: PLC0415
        counts = seed_run()
        logger.info(f'[排程] 月度股票清單更新完成：{counts}')
    except Exception as e:
        logger.error(f'[排程] 月度股票清單更新失敗：{e}')


# ── Job 4：外資台指期未平倉（TAIFEX）────────────────────────
@with_retry(max_retries=2, delay=60)
def job_fetch_futures_oi():
    """週一至五 15:30 爬取外資期貨未平倉，寫入 market_indicators"""
    today = date.today()
    logger.info(f'[排程] 外資期貨 OI 爬取：{today}')
    try:
        from crawler.taifex import fetch_futures_oi  # noqa: PLC0415
        ok = fetch_futures_oi(today)
        if ok:
            logger.info('[排程] 外資期貨 OI 寫入完成')
        else:
            logger.warning('[排程] 外資期貨 OI 無資料（非交易日或格式不符）')
    except Exception as e:
        logger.error(f'[排程] 外資期貨 OI 失敗：{e}')


# ── Job 5：新聞情緒評分（GPT，僅監控清單）──────────────────
def job_news_sentiment():
    """週一至五 16:00 爬取監控清單新聞並進行 GPT 情緒評分"""
    today = date.today()
    logger.info(f'[排程] 新聞情緒評分開始：{today}')
    try:
        conn = _get_conn()
        with conn.cursor() as cur:
            cur.execute("""
                SELECT s.stock_code
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                WHERE s.is_active = TRUE
                ORDER BY w.added_at
            """)
            codes = [r[0] for r in cur.fetchall()]
        conn.close()
    except Exception as e:
        logger.error(f'[排程] 讀取監控清單失敗：{e}')
        return

    if not codes:
        logger.info('[排程] 監控清單為空，跳過新聞情緒評分')
        return

    try:
        from gpt.sentiment import run_daily_sentiment  # noqa: PLC0415
        n = run_daily_sentiment(codes, today)
        logger.info(f'[排程] GPT 情緒評分完成：{n}/{len(codes)} 支')
    except Exception as e:
        logger.error(f'[排程] GPT 情緒評分失敗：{e}')

    # FinBERT 評分（接續 GPT，使用同一批 codes）
    try:
        from nlp.finbert import run_daily_finbert  # noqa: PLC0415
        n_fb = run_daily_finbert(codes, today)
        logger.info(f'[排程] FinBERT 評分完成：{n_fb}/{len(codes)} 支')
    except Exception as e:
        logger.error(f'[排程] FinBERT 評分失敗：{e}')


# ── Job 6：月營收爬取（MOPS，每月 10 日）────────────────────
@with_retry(max_retries=2, delay=120)
def job_monthly_revenue():
    """每月 10 日 10:00 爬取上個月的月營收"""
    today = date.today()
    # 取上個月
    if today.month == 1:
        y, m = today.year - 1, 12
    else:
        y, m = today.year, today.month - 1

    logger.info(f'[排程] 月營收爬取：{y}/{m:02d}')
    try:
        from crawler.mops import fetch_monthly_revenue  # noqa: PLC0415
        n = fetch_monthly_revenue(y, m)
        logger.info(f'[排程] 月營收寫入 {n} 筆')
    except Exception as e:
        logger.error(f'[排程] 月營收爬取失敗：{e}')


# ── Job 7：籌碼集中度（TDCC，每週五）────────────────────────
@with_retry(max_retries=2, delay=120)
def job_shareholder_stats():
    """每週五 18:00 爬取集保戶股東人數（最新可用日期）"""
    logger.info('[排程] 籌碼集中度（集保戶）爬取開始')
    try:
        from crawler.mops import fetch_shareholder_stats  # noqa: PLC0415
        n = fetch_shareholder_stats()
        logger.info(f'[排程] 籌碼集中度寫入 {n} 筆')
    except Exception as e:
        logger.error(f'[排程] 籌碼集中度爬取失敗：{e}')


# ── Job 9：存儲每日預測記錄（17:30，下午推播結束後）────────────
def job_save_predictions():
    """週一至五 17:30 存儲 V5/V6/V7 預測至 prediction_log"""
    today = date.today()
    logger.info(f'[排程] 存儲預測記錄：{today}')
    try:
        from ml.validate import save_daily_predictions  # noqa: PLC0415
        result = save_daily_predictions(target_date=today)
        logger.info(f'[排程] 預測記錄存儲完成：{result}')
    except Exception as e:
        logger.error(f'[排程] 存儲預測記錄失敗：{e}')


# ── Job 10：驗證預測 + 退化偵測（09:00）───────────────────────
def job_validate_predictions():
    """週一至五 09:00 驗證 3 日前預測，精確率退化時推播 LINE 告警"""
    today = date.today()
    logger.info(f'[排程] 驗證預測記錄：{today}')
    try:
        from ml.validate import validate_pending, detect_degradation  # noqa: PLC0415

        result = validate_pending(as_of_date=today)
        logger.info(f'[排程] 驗證完成：回填 {result["validated"]} 筆')

        # 各版本退化偵測
        for ver in [5, 6, 7]:
            deg = detect_degradation(ver)
            level = deg['level']
            if level == 'warning':
                logger.warning(f'[排程] V{ver} 模型退化警告：{deg["message"]}')
                try:
                    from notify.line_notify import push_text  # noqa: PLC0415
                    push_text(
                        f'⚠️ TSIA V{ver} 模型警告\n'
                        f'{deg["message"]}\n'
                        f'建議：{deg["action"]}'
                    )
                except Exception:
                    pass
            elif level == 'critical':
                logger.error(f'[排程] V{ver} 模型嚴重退化：{deg["message"]}')
                try:
                    from notify.line_notify import push_text  # noqa: PLC0415
                    push_text(
                        f'🔴 TSIA V{ver} 嚴重退化\n'
                        f'{deg["message"]}\n'
                        f'建議立即執行：{deg["action"]}'
                    )
                except Exception:
                    pass
                if ver in (6, 7):
                    try:
                        from ml.retrain import trigger_retrain  # noqa: PLC0415
                        trigger_retrain(ver, 'critical_degradation')
                    except Exception as e:
                        logger.error(f'[排程] V{ver} 觸發重訓失敗：{e}')
            else:
                logger.info(f'[排程] V{ver} {deg["message"]}')
    except Exception as e:
        logger.error(f'[排程] 驗證預測失敗：{e}')


# ── Job 11：週期性重訓（每週日 02:00）────────────────────────
def job_weekly_retrain():
    """每週日 02:00 對 V6 和 V7 執行定期重訓"""
    logger.info('[排程] 週期性重訓：V6 / V7 開始')
    try:
        from ml.retrain import trigger_retrain  # noqa: PLC0415
        for ver in (6, 7):
            started = trigger_retrain(ver, 'weekly_schedule')
            logger.info(
                f'[排程] V{ver} 週期性重訓{"已啟動" if started else "跳過（見上方原因）"}'
            )
    except Exception as e:
        logger.error(f'[排程] 週期性重訓失敗：{e}')


# ── 建立排程器 ────────────────────────────────────────────────
def create_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone=TAIPEI_TZ)

    scheduler.add_job(
        job_daily_update,
        CronTrigger(day_of_week='mon-fri', hour=14, minute=30, timezone=TAIPEI_TZ),
        id='daily_update',
        name='每日自動更新（爬蟲+指標+GPT）',
        max_instances=1,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        job_check_crawler,
        CronTrigger(day_of_week='mon-fri', hour=15, minute=30, timezone=TAIPEI_TZ),
        id='check_crawler',
        name='爬蟲完成確認',
        max_instances=1,
    )

    scheduler.add_job(
        job_update_stocks,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=0, timezone=TAIPEI_TZ),
        id='update_stocks',
        name='月度股票清單更新',
        max_instances=1,
    )

    scheduler.add_job(
        job_fetch_futures_oi,
        CronTrigger(day_of_week='mon-fri', hour=15, minute=30, timezone=TAIPEI_TZ),
        id='fetch_futures_oi',
        name='外資台指期未平倉（TAIFEX）',
        max_instances=1,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        job_news_sentiment,
        CronTrigger(day_of_week='mon-fri', hour=16, minute=0, timezone=TAIPEI_TZ),
        id='news_sentiment',
        name='新聞情緒評分（GPT，監控清單）',
        max_instances=1,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        job_monthly_revenue,
        CronTrigger(day=10, hour=10, minute=0, timezone=TAIPEI_TZ),
        id='monthly_revenue',
        name='月營收爬取（MOPS，每月 10 日）',
        max_instances=1,
        misfire_grace_time=3600,
    )

    scheduler.add_job(
        job_shareholder_stats,
        CronTrigger(day_of_week='fri', hour=18, minute=0, timezone=TAIPEI_TZ),
        id='shareholder_stats',
        name='籌碼集中度（TDCC，每週五）',
        max_instances=1,
        misfire_grace_time=3600,
    )

    scheduler.add_job(
        job_afternoon_push,
        CronTrigger(day_of_week='mon-fri', hour=17, minute=0, timezone=TAIPEI_TZ),
        id='afternoon_push',
        name='下午推播（補抓法人+GPT+LINE）',
        max_instances=1,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        job_save_predictions,
        CronTrigger(day_of_week='mon-fri', hour=17, minute=30, timezone=TAIPEI_TZ),
        id='save_predictions',
        name='存儲每日預測記錄（V5/V6/V7）',
        max_instances=1,
        misfire_grace_time=600,
    )

    scheduler.add_job(
        job_validate_predictions,
        CronTrigger(day_of_week='mon-fri', hour=18, minute=30, timezone=TAIPEI_TZ),
        id='validate_predictions',
        name='驗證 3 日前預測 + 退化偵測',
        max_instances=1,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        job_weekly_retrain,
        CronTrigger(day_of_week='sun', hour=2, minute=0, timezone=TAIPEI_TZ),
        id='weekly_retrain',
        name='週期性重訓 V6/V7（每週日 02:00）',
        max_instances=1,
        misfire_grace_time=3600,
    )

    scheduler.add_listener(_on_job_submitted, EVENT_JOB_SUBMITTED)
    scheduler.add_listener(_on_job_executed, EVENT_JOB_EXECUTED)
    scheduler.add_listener(_on_job_error,    EVENT_JOB_ERROR)

    return scheduler
