"""
新聞情緒評分模組 — GPT 驅動

使用 OpenAI GPT 對鉅亨網新聞標題進行情緒評分（-1 到 1）。
僅處理監控清單中的股票，降低 API 成本。

CLI 用法：
  python -m gpt.sentiment --code 2330
  python -m gpt.sentiment --watchlist
  python -m gpt.sentiment --watchlist --date 2025-04-28
"""
import argparse
import json
import logging
import os
from datetime import date
from typing import Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

# 使用 gpt-4o-mini 降低情緒評分成本
GPT_MODEL = os.getenv('OPENAI_SENTIMENT_MODEL', 'gpt-4o-mini')


def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def score_news_batch(articles: list[str]) -> float:
    """
    傳入最多 10 篇新聞標題，使用 GPT 評估整體投資情緒。
    回傳 -1.0（非常負面）到 1.0（非常正面）的浮點數。
    GPT 呼叫失敗時回傳 0.0（中性）。
    """
    if not articles:
        return 0.0

    titles = '\n'.join(f'{i + 1}. {t}' for i, t in enumerate(articles[:10]))
    prompt = (
        f'以下是台股相關新聞標題，請評估對該股票投資人的整體情緒影響。\n\n'
        f'新聞標題：\n{titles}\n\n'
        f'請僅回傳 JSON 物件，格式：{{"score": 0.3, "reason": "簡短說明"}}\n'
        f'score 範圍：-1（非常負面）到 1（非常正面），0 表示中性。'
    )

    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    try:
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {'role': 'system', 'content': '你是台股投資情緒分析師，客觀評估新聞標題的市場情緒。'},
                {'role': 'user', 'content': prompt},
            ],
            temperature=0.1,
            max_tokens=100,
            response_format={'type': 'json_object'},
        )
        data = json.loads(response.choices[0].message.content)
        score = float(data.get('score', 0.0))
        return max(-1.0, min(1.0, score))
    except Exception as e:
        logger.warning(f'[情緒] GPT 評分失敗：{e}')
        return 0.0


def run_daily_sentiment(stock_codes: list[str], target_date: Optional[date] = None) -> int:
    """
    對指定股票清單爬取當日新聞並進行 GPT 情緒評分。
    寫入 news_articles + news_sentiment 兩張資料表。
    回傳成功寫入 news_sentiment 的筆數。
    """
    from crawler.news import fetch_stock_news, save_articles

    if target_date is None:
        target_date = date.today()

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT stock_code, id FROM stocks WHERE stock_code = ANY(%s) AND is_active = TRUE',
                (stock_codes,),
            )
            stock_map = {row[0]: row[1] for row in cur.fetchall()}
    finally:
        conn.close()

    written = 0
    for code in stock_codes:
        stock_id = stock_map.get(code)
        if not stock_id:
            logger.warning(f'[情緒] 找不到股票 {code}，跳過')
            continue

        articles = fetch_stock_news(code, target_date)
        if not articles:
            logger.debug(f'[情緒] {code} {target_date} 無新聞，跳過')
            continue

        conn = _get_conn()
        try:
            save_articles(stock_id, target_date, articles, conn)

            score = score_news_batch([a['title'] for a in articles[:10]])

            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO news_sentiment
                        (stock_id, date, article_count, sentiment_score)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (stock_id, date) DO UPDATE SET
                        article_count   = EXCLUDED.article_count,
                        sentiment_score = EXCLUDED.sentiment_score
                """, (stock_id, target_date, len(articles), score))
            conn.commit()
            written += 1
            logger.info(f'[情緒] {code} {target_date}  score={score:+.3f}  ({len(articles)} 篇)')
        except Exception as e:
            logger.error(f'[情緒] {code} 處理失敗：{e}')
        finally:
            conn.close()

    return written


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='新聞情緒評分（GPT）')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--code',      help='股票代號')
    group.add_argument('--watchlist', action='store_true', help='監控清單所有股票')
    ap.add_argument('--date', help='YYYY-MM-DD，不填取今日')
    args = ap.parse_args()

    target_date = date.fromisoformat(args.date) if args.date else date.today()

    if args.code:
        codes = [args.code]
    else:
        conn = _get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT s.stock_code
                    FROM watchlist w
                    JOIN stocks s ON s.id = w.stock_id
                    WHERE s.is_active = TRUE
                    ORDER BY w.added_at
                """)
                codes = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()

    if not codes:
        print('無股票可處理')
        return

    n = run_daily_sentiment(codes, target_date)
    print(f'完成：寫入 {n} 筆情緒評分（{target_date}）')


if __name__ == '__main__':
    main()
