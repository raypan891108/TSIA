"""
FinBERT 中文金融情緒評分模組

使用 hw2942/bert-base-chinese-finetuned-finance-news-sentiment-v2
對新聞標題進行情緒評分，並將結果寫入 news_sentiment 表的 finbert 欄位。

CLI 用法：
    python -m nlp.finbert --code 2330
    python -m nlp.finbert --all --date 2026-04-30
"""
import argparse
import logging
import os
from datetime import date
from typing import Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv(
    'FINBERT_MODEL',
    'lxyuan/distilbert-base-multilingual-cased-sentiments-student',
)
BATCH_SIZE = 16
MAX_TITLES = 20     # 每支股票最多評分篇數
MAX_LEN    = 128    # token 上限

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline as hf_pipeline
        logger.info(f'[FinBERT] 載入模型：{MODEL_NAME}（首次需下載，請稍候）')
        _pipeline = hf_pipeline(
            'text-classification',
            model=MODEL_NAME,
            top_k=None,
            device=-1,      # CPU；如有 GPU 改為 0
            truncation=True,
            max_length=MAX_LEN,
        )
        logger.info('[FinBERT] 模型載入完成')
    return _pipeline


def _label_probs(result: list[dict]) -> dict[str, float]:
    """
    把 pipeline 回傳的 [{label: ..., score: ...}] 轉成
    {positive: p, neutral: n, negative: q}。
    相容 LABEL_X 格式與具名格式。
    """
    pos_keys = {'positive', 'POSITIVE', 'LABEL_2', 'pos'}
    neg_keys = {'negative', 'NEGATIVE', 'LABEL_0', 'neg'}
    neu_keys = {'neutral',  'NEUTRAL',  'LABEL_1', 'neu'}

    p, n, u = 0.0, 0.0, 0.0
    for item in result:
        label = item['label']
        score = float(item['score'])
        if label in pos_keys:
            p = score
        elif label in neg_keys:
            n = score
        elif label in neu_keys:
            u = score

    # 萬一模型只有 2 個 label（positive / negative）
    if p + n + u < 0.01:
        p = u = n = 1 / 3

    return {'positive': p, 'neutral': u, 'negative': n}


def score_titles(titles: list[str]) -> dict:
    """
    對一組新聞標題進行 FinBERT 情緒評分，回傳聚合結果。

    Returns:
        {
            'score':    float,   # positive_prob - negative_prob，範圍 -1~1
            'positive': float,   # 平均正向機率
            'neutral':  float,   # 平均中性機率
            'negative': float,   # 平均負向機率
            'count':    int,     # 評分篇數
        }
    """
    if not titles:
        return {'score': 0.0, 'positive': 0.0, 'neutral': 1.0, 'negative': 0.0, 'count': 0}

    pipe   = _get_pipeline()
    subset = titles[:MAX_TITLES]
    agg    = {'positive': 0.0, 'neutral': 0.0, 'negative': 0.0}

    for i in range(0, len(subset), BATCH_SIZE):
        batch   = subset[i:i + BATCH_SIZE]
        results = pipe(batch)
        for r in results:
            probs = _label_probs(r if isinstance(r, list) else [r])
            for k in agg:
                agg[k] += probs[k]

    n = len(subset)
    for k in agg:
        agg[k] /= n

    agg['score'] = round(agg['positive'] - agg['negative'], 4)
    agg['count'] = n
    return agg


def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def run_daily_finbert(
    stock_codes: list[str],
    target_date: Optional[date] = None,
) -> int:
    """
    對指定股票清單執行 FinBERT 情緒評分，更新 news_sentiment 表。
    回傳成功更新的筆數。
    """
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
            continue

        conn = _get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT title FROM news_articles
                    WHERE stock_id = %s AND date = %s
                    ORDER BY id
                    LIMIT %s
                """, (stock_id, target_date, MAX_TITLES))
                titles = [r[0] for r in cur.fetchall()]

            if not titles:
                logger.debug(f'[FinBERT] {code} {target_date} 無新聞，跳過')
                continue

            result = score_titles(titles)

            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO news_sentiment
                        (stock_id, date, article_count,
                         finbert_score, finbert_positive, finbert_neutral, finbert_negative)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (stock_id, date) DO UPDATE SET
                        finbert_score    = EXCLUDED.finbert_score,
                        finbert_positive = EXCLUDED.finbert_positive,
                        finbert_neutral  = EXCLUDED.finbert_neutral,
                        finbert_negative = EXCLUDED.finbert_negative
                """, (
                    stock_id, target_date, result['count'],
                    result['score'], result['positive'],
                    result['neutral'], result['negative'],
                ))
            conn.commit()
            written += 1
            logger.info(
                f'[FinBERT] {code} {target_date}  '
                f'score={result["score"]:+.3f}  '
                f'pos={result["positive"]:.3f}  '
                f'neg={result["negative"]:.3f}  '
                f'({result["count"]} 篇)'
            )
        except Exception as e:
            logger.error(f'[FinBERT] {code} 處理失敗：{e}')
        finally:
            conn.close()

    return written


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='FinBERT 情緒評分（中文金融 BERT）')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--code', help='股票代號')
    group.add_argument('--all',  action='store_true', help='所有主動追蹤股票')
    ap.add_argument('--date', help='YYYY-MM-DD，不填取今日')
    args = ap.parse_args()

    target_date = date.fromisoformat(args.date) if args.date else date.today()

    if args.code:
        codes = [args.code]
    else:
        conn = _get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute('SELECT stock_code FROM stocks WHERE is_active = TRUE ORDER BY stock_code')
                codes = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()

    if not codes:
        print('無股票可處理')
        return

    print(f'開始 FinBERT 評分：{len(codes)} 支股票，{target_date}')
    n = run_daily_finbert(codes, target_date)
    print(f'完成：寫入 {n} 筆 FinBERT 評分')


if __name__ == '__main__':
    main()
