"""
財經新聞爬蟲 — 鉅亨網 (cnyes.com)

API：https://news.cnyes.com/api/v3/news/category/tw_stock
回傳指定股票代號的最新新聞標題，存入 news_articles 資料表。

CLI 用法：
  python -m crawler.news --code 2330
  python -m crawler.news --code 2330 --date 2025-03-28
"""
import argparse
import logging
import os
import random
import time
from datetime import date, datetime, timedelta, timezone

import psycopg2
import psycopg2.extras
import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

_BASE_URL = 'https://news.cnyes.com/api/v3/news/category/tw_stock'
_HEADERS  = {
    'User-Agent': (
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
    ),
    'Accept': 'application/json',
    'Referer': 'https://news.cnyes.com/',
}


def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def fetch_stock_news(stock_code: str, target_date: date = None, limit: int = 20) -> list[dict]:
    """
    爬取指定股票當日新聞，回傳 list[{'title': ..., 'url': ..., 'source': ...}]。
    target_date 不填取今日。
    """
    if target_date is None:
        target_date = date.today()

    # 轉換為 Unix timestamp（亞洲/台北時間）
    tz_taipei = timezone(timedelta(hours=8))
    start_ts  = int(datetime(target_date.year, target_date.month, target_date.day,
                             0, 0, 0, tzinfo=tz_taipei).timestamp())
    end_ts    = start_ts + 86400 - 1

    params = {
        'limit':   limit,
        'startAt': start_ts,
        'endAt':   end_ts,
        'keyword': stock_code,
    }

    try:
        time.sleep(random.uniform(1, 2))
        resp = requests.get(_BASE_URL, params=params, headers=_HEADERS, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f'[新聞] {stock_code} 請求失敗：{e}')
        return []

    items = data.get('items', {}).get('data', [])
    if not items:
        # 備用：直接取 items list
        items = data.get('items', []) if isinstance(data.get('items'), list) else []

    articles = []
    for item in items:
        title = item.get('title') or item.get('summary', '')
        if not title:
            continue
        market = item.get('market', 'cnyes')
        articles.append({
            'title':  title.strip(),
            'url':    f"https://news.cnyes.com/news/id/{item.get('newsId', '')}",
            'source': market if isinstance(market, str) else 'cnyes',
        })

    logger.debug(f'[新聞] {stock_code} {target_date} 取得 {len(articles)} 篇')
    return articles


def save_articles(stock_id: int, target_date: date, articles: list[dict], conn) -> int:
    """將新聞文章批次寫入 news_articles，回傳寫入筆數"""
    if not articles:
        return 0
    records = [
        {
            'stock_id': stock_id,
            'date':     target_date,
            'title':    a['title'][:500],
            'source':   a.get('source', 'cnyes'),
            'url':      a.get('url', ''),
        }
        for a in articles
    ]
    sql = """
        INSERT INTO news_articles (stock_id, date, title, source, url)
        VALUES (%(stock_id)s, %(date)s, %(title)s, %(source)s, %(url)s)
        ON CONFLICT DO NOTHING
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, records, page_size=100)
    conn.commit()
    return len(records)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='財經新聞爬蟲（鉅亨網）')
    ap.add_argument('--code', required=True, help='股票代號')
    ap.add_argument('--date', help='YYYY-MM-DD，不填取今日')
    args = ap.parse_args()

    target_date = date.fromisoformat(args.date) if args.date else date.today()
    articles    = fetch_stock_news(args.code, target_date)

    if not articles:
        print(f'{args.code} {target_date} 無新聞')
        return

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM stocks WHERE stock_code = %s", (args.code,))
            row = cur.fetchone()
        if not row:
            print(f'找不到股票 {args.code}')
            return
        n = save_articles(row[0], target_date, articles, conn)
        print(f'寫入 {n} 篇新聞（{args.code} {target_date}）')
        for a in articles[:5]:
            print(f'  - {a["title"][:60]}')
    finally:
        conn.close()


if __name__ == '__main__':
    main()
