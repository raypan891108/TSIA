import os
import re
import time
import random
import logging
import psycopg2
import psycopg2.extras
import requests
from datetime import date, datetime
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-5s [%(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


class BaseCrawler:
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': (
                'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/124.0.0.0 Safari/537.36'
            )
        })

    # ── HTTP ────────────────────────────────────────────────────
    def get(self, url: str, params: dict = None, retries: int = 3) -> dict | None:
        for attempt in range(1, retries + 1):
            try:
                time.sleep(random.uniform(2, 4))
                resp = self.session.get(url, params=params, timeout=30)
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.Timeout:
                self.logger.warning(f'請求逾時 (第 {attempt} 次)：{url}')
            except requests.exceptions.HTTPError as e:
                self.logger.warning(f'HTTP 錯誤 {e} (第 {attempt} 次)：{url}')
            except Exception as e:
                self.logger.warning(f'請求失敗 {e} (第 {attempt} 次)：{url}')

            if attempt < retries:
                time.sleep(10)

        self.logger.error(f'已達最大重試次數，放棄：{url}')
        return None

    # ── 資料轉換 ─────────────────────────────────────────────────
    def parse_number(self, value: str) -> float | None:
        if value is None:
            return None
        value = str(value).strip().replace(',', '')
        if value in ('--', '-', '', 'N/A'):
            return None
        try:
            return float(value)
        except ValueError:
            return None

    def parse_sign(self, html_str: str) -> str:
        """解析 TWSE 漲跌符號 HTML tag，回傳 '+' 或 '-' 或 ''"""
        if not html_str:
            return ''
        if 'red' in html_str:
            return '+'
        if 'green' in html_str:
            return '-'
        return ''

    def parse_change(self, sign_html: str, value_str: str) -> float | None:
        """合併漲跌符號與數值"""
        sign = self.parse_sign(sign_html)
        val = self.parse_number(value_str)
        if val is None:
            return None
        return val if sign != '-' else -val

    # ── 資料庫 ───────────────────────────────────────────────────
    def get_conn(self):
        return psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=int(os.getenv('POSTGRES_PORT', 5432)),
            dbname=os.getenv('POSTGRES_DB', 'tsia'),
            user=os.getenv('POSTGRES_USER'),
            password=os.getenv('POSTGRES_PASSWORD'),
        )

    def get_stock_id_map(self, conn) -> dict:
        """回傳 {stock_code: id} 對應表（僅 is_active=TRUE）"""
        with conn.cursor() as cur:
            cur.execute("SELECT stock_code, id FROM stocks WHERE is_active = TRUE")
            return {row[0]: row[1] for row in cur.fetchall()}

    def upsert(self, conn, sql: str, records: list[dict]) -> int:
        """批次 upsert，回傳寫入筆數"""
        if not records:
            return 0
        with conn.cursor() as cur:
            psycopg2.extras.execute_batch(cur, sql, records, page_size=500)
        conn.commit()
        return len(records)
