"""
排程器獨立進程入口點

由 docker-compose 的 scheduler service 執行：
  python scheduler_main.py
"""
import logging
import signal
import sys
import threading
import time
from datetime import datetime

import pytz

from api.scheduler import create_scheduler

TAIPEI_TZ = pytz.timezone('Asia/Taipei')

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s %(name)s — %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


def _catchup_missed_jobs() -> None:
    """啟動時補執行在重啟期間錯過的重要排程任務（只在平日的關鍵時間窗內觸發）。"""
    from api.scheduler import job_afternoon_push, job_daily_update
    now = datetime.now(TAIPEI_TZ)
    if now.weekday() >= 5:
        return
    h, m = now.hour, now.minute
    if 17 <= h < 18:
        logger.info(f'[startup] 偵測到 {h}:{m:02d} 啟動（afternoon_push 視窗），補執行...')
        threading.Thread(target=job_afternoon_push, daemon=True).start()
    elif (h == 14 and m >= 30) or (h == 15 and m < 30):
        logger.info(f'[startup] 偵測到 {h}:{m:02d} 啟動（daily_update 視窗），補執行...')
        threading.Thread(target=job_daily_update, daemon=True).start()


def main():
    scheduler = create_scheduler()
    scheduler.start()
    logger.info('排程器已啟動（獨立進程模式）')
    for job in scheduler.get_jobs():
        logger.info(f'  [{job.id}] {job.name}  下次執行：{job.next_run_time}')
    _catchup_missed_jobs()

    def _shutdown(signum, frame):
        logger.info('收到關閉訊號，等待排程任務完成（最多 30 秒）...')
        scheduler.shutdown(wait=True)
        logger.info('排程器已正常關閉')
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        pass


if __name__ == '__main__':
    main()
