"""
MOPS / TDCC 爬蟲

功能：
  月營收  — POST https://mops.twse.com.tw/server-java/t05st10_ifrs
  籌碼集中度 — POST https://www.tdcc.com.tw/smWeb/QryStockAjax.do

CLI 用法：
  python -m crawler.mops --mode revenue --year 2025 --month 3
  python -m crawler.mops --mode revenue --backfill 2022-01 2025-12
  python -m crawler.mops --mode shareholder
  python -m crawler.mops --mode shareholder --date 20250328
"""
import argparse
import logging
import os
import random
import time
from datetime import date, datetime

import psycopg2
import psycopg2.extras
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

_MOPS_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
    ),
    'Content-Type': 'application/x-www-form-urlencoded',
    'Referer': 'https://mops.twse.com.tw/',
}
_TDCC_BASE_URL = 'https://www.tdcc.com.tw/portal/zh/smWeb/qryStock'
_TDCC_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
    ),
    'Referer': _TDCC_BASE_URL,
}


def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def _parse_num(s) -> float | None:
    if not s:
        return None
    s = str(s).strip().replace(',', '').replace('%', '')
    if s in ('--', '-', '', 'N/A', 'n/a', '－'):
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ── 月營收 ────────────────────────────────────────────────────

def fetch_monthly_revenue(year: int, month: int) -> int:
    """爬取指定年月所有股票月營收，寫入 monthly_revenue，回傳寫入筆數"""
    logger.info(f'[月營收] 爬取 {year}/{month:02d}')
    url  = 'https://mops.twse.com.tw/server-java/t05st10_ifrs'
    data = f'encodeURIComponent=1&step=1&syear={year}&smonth={month}'

    try:
        time.sleep(random.uniform(2, 4))
        resp = requests.post(url, data=data, headers=_MOPS_HEADERS, timeout=30)
        resp.encoding = 'big5'
        html = resp.text
    except Exception as e:
        logger.error(f'[月營收] 請求失敗：{e}')
        return 0

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT stock_code, id FROM stocks WHERE is_active = TRUE")
            stock_map = {row[0]: row[1] for row in cur.fetchall()}

        soup = BeautifulSoup(html, 'lxml')
        records = []
        for table in soup.find_all('table'):
            for row in table.find_all('tr'):
                cells = [td.get_text(strip=True) for td in row.find_all('td')]
                if len(cells) < 10:
                    continue
                code = cells[0].strip()
                if code not in stock_map:
                    continue
                records.append({
                    'stock_id':           stock_map[code],
                    'year':               year,
                    'month':              month,
                    'revenue':            int(v) if (v := _parse_num(cells[2])) else None,
                    'revenue_prev_month': int(v) if (v := _parse_num(cells[3])) else None,
                    'revenue_prev_year':  int(v) if (v := _parse_num(cells[4])) else None,
                    'mom_pct':            _parse_num(cells[5]),
                    'yoy_pct':            _parse_num(cells[6]),
                    'cumulative_revenue': int(v) if (v := _parse_num(cells[7])) else None,
                    'cumulative_yoy_pct': _parse_num(cells[9]),
                })

        if not records:
            logger.warning(f'[月營收] 無資料（{year}/{month:02d}），可能尚未公布')
            return 0

        sql = """
            INSERT INTO monthly_revenue
                (stock_id, year, month, revenue, revenue_prev_month, revenue_prev_year,
                 mom_pct, yoy_pct, cumulative_revenue, cumulative_yoy_pct)
            VALUES
                (%(stock_id)s, %(year)s, %(month)s, %(revenue)s, %(revenue_prev_month)s,
                 %(revenue_prev_year)s, %(mom_pct)s, %(yoy_pct)s,
                 %(cumulative_revenue)s, %(cumulative_yoy_pct)s)
            ON CONFLICT (stock_id, year, month) DO UPDATE SET
                revenue             = EXCLUDED.revenue,
                revenue_prev_month  = EXCLUDED.revenue_prev_month,
                revenue_prev_year   = EXCLUDED.revenue_prev_year,
                mom_pct             = EXCLUDED.mom_pct,
                yoy_pct             = EXCLUDED.yoy_pct,
                cumulative_revenue  = EXCLUDED.cumulative_revenue,
                cumulative_yoy_pct  = EXCLUDED.cumulative_yoy_pct
        """
        with conn.cursor() as cur:
            psycopg2.extras.execute_batch(cur, sql, records, page_size=500)
        conn.commit()
        logger.info(f'[月營收] 寫入 {len(records)} 筆')
        return len(records)
    finally:
        conn.close()


def backfill_revenue(start: str, end: str = None) -> int:
    """補抓歷史月營收。start/end 格式：'YYYY-MM'"""
    sy, sm = map(int, start.split('-'))
    if end:
        ey, em = map(int, end.split('-'))
    else:
        today = date.today()
        ey, em = today.year, today.month - 1
        if em == 0:
            ey, em = today.year - 1, 12

    total, y, m = 0, sy, sm
    while (y, m) <= (ey, em):
        total += fetch_monthly_revenue(y, m)
        m += 1
        if m > 12:
            m, y = 1, y + 1
        time.sleep(random.uniform(3, 6))
    return total


# ── 籌碼集中度（集保戶） ──────────────────────────────────────

def _get_tdcc_session() -> tuple[requests.Session, list[str], str]:
    """
    取得 TDCC session、可查詢日期清單（YYYYMMDD 由新到舊）與 CSRF token。
    回傳 (session, dates, csrf_token)
    """
    s = requests.Session()
    s.headers.update(_TDCC_HEADERS)
    try:
        resp = s.get(_TDCC_BASE_URL, timeout=20)
        soup = BeautifulSoup(resp.text, 'lxml')
        token = ''
        token_inp = soup.find('input', {'name': 'SYNCHRONIZER_TOKEN'})
        if token_inp:
            token = token_inp.get('value', '')
        dates = sorted(
            {opt['value'] for opt in soup.find_all('option')
             if opt.get('value', '').isdigit() and len(opt['value']) == 8},
            reverse=True,
        )
        return s, dates, token
    except Exception as e:
        logger.warning(f'[集保] 初始化 session 失敗：{e}')
        return s, [], ''


def _fetch_one_count(s: requests.Session, token: str, code: str, stk_date: str) -> int | None:
    """爬取單支股票指定日期的合計股東人數（需傳入 session 和 CSRF token）"""
    data = {
        'SYNCHRONIZER_TOKEN': token,
        'SYNCHRONIZER_URI':   '/portal/zh/smWeb/qryStock',
        'method':             'submit',
        'firDate':            stk_date,
        'scaDate':            stk_date,
        'sqlMethod':          'StockNo',
        'stockNo':            code,
        'stockName':          '',
    }
    try:
        resp = s.post(_TDCC_BASE_URL, data=data, timeout=20)
        soup = BeautifulSoup(resp.text, 'lxml')
        # 新格式：table.table 的最後有效數據行
        # cells[1] 含「合計」（含全形空格），cells[2] 是股東人數
        for table in soup.find_all('table', class_='table'):
            for row in reversed(table.find_all('tr')):
                cells = [td.get_text(strip=True).replace('　', '') for td in row.find_all('td')]
                if len(cells) >= 3 and '合計' in cells[1]:
                    v = _parse_num(cells[2])
                    return int(v) if v else None
    except Exception as e:
        logger.debug(f'[集保] {code} 失敗：{e}')
    return None


def fetch_shareholder_stats(target_date: str = None) -> int:
    """
    爬取指定日期（YYYYMMDD）集保戶股東人數。
    不填 target_date 則取最新可用日期。
    回傳寫入筆數。
    """
    sess, dates, token = _get_tdcc_session()
    if not dates:
        logger.error('[集保] 無法取得日期清單')
        return 0

    stk_date  = target_date if (target_date and target_date in dates) else dates[0]
    prev_date = dates[1] if len(dates) > 1 else None
    as_date   = datetime.strptime(stk_date, '%Y%m%d').date()
    logger.info(f'[集保] 爬取 {stk_date}（前期：{prev_date}）')

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT stock_code, id FROM stocks WHERE is_active = TRUE")
            stock_map = {row[0]: row[1] for row in cur.fetchall()}

            prev_counts: dict[int, int] = {}
            if prev_date:
                cur.execute(
                    "SELECT stock_id, shareholder_count FROM shareholder_stats WHERE date = %s",
                    (datetime.strptime(prev_date, '%Y%m%d').date(),),
                )
                prev_counts = {r[0]: r[1] for r in cur.fetchall()}

        records = []
        total = len(stock_map)
        for i, (code, stock_id) in enumerate(stock_map.items(), 1):
            # TDCC CSRF token 為一次性，每次查詢需重新取得
            s2, _, tk2 = _get_tdcc_session()
            count = _fetch_one_count(s2, tk2, code, stk_date)
            if count is None:
                continue
            prev  = prev_counts.get(stock_id)
            chg_n = (count - prev) if prev is not None else None
            chg_p = (chg_n / prev) if (prev and prev > 0 and chg_n is not None) else None
            records.append({
                'stock_id':          stock_id,
                'date':              as_date,
                'shareholder_count': count,
                'change_count':      chg_n,
                'change_pct':        round(chg_p, 6) if chg_p is not None else None,
            })
            if i % 50 == 0:
                logger.info(f'[集保] {i}/{total}')
            time.sleep(random.uniform(1.5, 3))

        if not records:
            return 0

        sql = """
            INSERT INTO shareholder_stats
                (stock_id, date, shareholder_count, change_count, change_pct)
            VALUES
                (%(stock_id)s, %(date)s, %(shareholder_count)s,
                 %(change_count)s, %(change_pct)s)
            ON CONFLICT (stock_id, date) DO UPDATE SET
                shareholder_count = EXCLUDED.shareholder_count,
                change_count      = EXCLUDED.change_count,
                change_pct        = EXCLUDED.change_pct
        """
        with conn.cursor() as cur:
            psycopg2.extras.execute_batch(cur, sql, records, page_size=200)
        conn.commit()
        logger.info(f'[集保] 寫入 {len(records)} 筆')
        return len(records)
    finally:
        conn.close()


# ── CLI ───────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='MOPS/TDCC 爬蟲')
    ap.add_argument('--mode', choices=['revenue', 'shareholder'], required=True)
    ap.add_argument('--year',     type=int)
    ap.add_argument('--month',    type=int)
    ap.add_argument('--backfill', nargs=2, metavar=('START', 'END'))
    ap.add_argument('--date',     help='集保戶日期 YYYYMMDD')
    args = ap.parse_args()

    if args.mode == 'revenue':
        if args.backfill:
            n = backfill_revenue(args.backfill[0], args.backfill[1])
        else:
            today = date.today()
            y = args.year  or today.year
            m = args.month or (today.month - 1 or 12)
            n = fetch_monthly_revenue(y, m)
        print(f'月營收：寫入 {n} 筆')
    else:
        n = fetch_shareholder_stats(args.date)
        print(f'集保戶：寫入 {n} 筆')


if __name__ == '__main__':
    main()
