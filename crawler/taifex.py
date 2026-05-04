"""
TAIFEX 爬蟲 — 外資台指期大額交易人未平倉

資料來源：https://www.taifex.com.tw/cht/3/largeTraderFutDown
回傳外資（外資及陸資）在台股期貨（臺股期貨/TX）的多空未平倉口數。

CLI 用法：
  python -m crawler.taifex                      # 爬今日
  python -m crawler.taifex --date 2025-03-31
  python -m crawler.taifex --backfill 2022-01-01 2025-12-31
"""
import argparse
import io
import logging
import os
import random
import time
from datetime import date, timedelta

import psycopg2
import psycopg2.extras
import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

_VIEW_URL = 'https://www.taifex.com.tw/cht/3/largeTraderFutView'
_DOWN_URL = 'https://www.taifex.com.tw/cht/3/largeTraderFutDown'
_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
    ),
    'Referer': 'https://www.taifex.com.tw/cht/3/largeTraderFutView',
    'Content-Type': 'application/x-www-form-urlencoded',
}
# 目標合約關鍵字（前十大交易人净多口數 = 大額交易人市場情緒代理）
_CONTRACT_KEYWORDS = ('臺股期貨', '台股期貨', 'TX')


def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def _parse_num(s: str) -> int | None:
    if not s:
        return None
    s = s.strip().replace(',', '')
    if s in ('--', '-', ''):
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _get_session() -> requests.Session:
    """建立帶有 TAIFEX session cookie 的請求 session"""
    s = requests.Session()
    s.headers.update(_HEADERS)
    try:
        s.get(_VIEW_URL, timeout=15)
    except Exception:
        pass
    return s


def fetch_futures_oi(target_date: date = None) -> bool:
    """
    爬取指定日期的大額交易人台指期前十大淨多口數（外資/大額交易人市場情緒代理），
    寫入 market_indicators。target_date 不填則取今日。回傳是否成功。

    資料來源：TAIFEX 大額交易人未平倉 CSV（largeTraderFutDown）
    欄位格式：日期,商品,商品名稱,到期月份,交易人類別,前五大買,前五大賣,前十大買,前十大賣,全市場OI
    取 TX + 到期月份=999999（全月加總）+ 交易人類別=0 的行，計算前十大淨多口數。
    """
    if target_date is None:
        target_date = date.today()

    date_str = target_date.strftime('%Y/%m/%d')
    logger.info(f'[TAIFEX] 爬取大額交易人台指期未平倉：{date_str}')

    data = f'menuid1=&queryStartDate={date_str}&queryEndDate={date_str}'
    try:
        time.sleep(random.uniform(1, 2))
        s = _get_session()
        resp = s.post(_DOWN_URL, data=data, timeout=30)
        text = resp.content.decode('big5', errors='replace')
    except Exception as e:
        logger.error(f'[TAIFEX] 請求失敗：{e}')
        return False

    oi_long = oi_short = None

    # CSV 欄位：日期,商品(契約),商品名稱,到期月份,交易人類別,前五大買,前五大賣,前十大買,前十大賣,全市場OI
    # 找 TX + 到期月份=999999（全月加總）+ 交易人類別=0
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 10:
            continue
        is_contract = any(kw in parts[1] for kw in _CONTRACT_KEYWORDS)
        is_total    = parts[3].strip() == '999999'
        is_type0    = parts[4].strip() == '0'
        if is_contract and is_total and is_type0:
            oi_long  = _parse_num(parts[7])   # 前十大買方
            oi_short = _parse_num(parts[8])   # 前十大賣方
            logger.debug(f'[TAIFEX] 解析成功：前十大買={oi_long} 空={oi_short}')
            break

    oi_net = (oi_long - oi_short) if (oi_long is not None and oi_short is not None) else None

    if oi_net is None:
        logger.warning(f'[TAIFEX] 無法解析 {date_str}，可能非交易日或格式不符')
        return False

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO market_indicators (date, futures_oi_long, futures_oi_short, futures_oi_net)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (date) DO UPDATE SET
                    futures_oi_long  = EXCLUDED.futures_oi_long,
                    futures_oi_short = EXCLUDED.futures_oi_short,
                    futures_oi_net   = EXCLUDED.futures_oi_net
            """, (target_date, oi_long, oi_short, oi_net))
        conn.commit()
        logger.info(f'[TAIFEX] {date_str} 多={oi_long:,} 空={oi_short:,} 淨={oi_net:+,}')
        return True
    finally:
        conn.close()


def backfill_futures_oi(start: str, end: str = None) -> int:
    """補抓歷史期貨未平倉。start/end 格式：'YYYY-MM-DD'"""
    d = date.fromisoformat(start)
    e = date.fromisoformat(end) if end else date.today()

    ok = 0
    while d <= e:
        if d.weekday() < 5:   # 僅平日
            if fetch_futures_oi(d):
                ok += 1
            time.sleep(random.uniform(1.5, 3))
        d += timedelta(days=1)
    return ok


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='TAIFEX 外資期貨未平倉爬蟲')
    ap.add_argument('--date',     help='YYYY-MM-DD，不填取今日')
    ap.add_argument('--backfill', nargs=2, metavar=('START', 'END'), help='YYYY-MM-DD')
    args = ap.parse_args()

    if args.backfill:
        n = backfill_futures_oi(args.backfill[0], args.backfill[1])
        print(f'補抓完成，共寫入 {n} 筆')
    else:
        d = date.fromisoformat(args.date) if args.date else date.today()
        ok = fetch_futures_oi(d)
        print('成功' if ok else '失敗（非交易日或無資料）')


if __name__ == '__main__':
    main()
