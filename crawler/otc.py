"""
OTC 爬蟲：上櫃每日收盤行情 + 三大法人買賣超
"""
from datetime import date
from .base import BaseCrawler

PRICES_URL = 'https://www.tpex.org.tw/web/stock/aftertrading/daily_close_quotes/stk_quote_result.php'
INSTITUTION_URL = 'https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php'


class OtcCrawler(BaseCrawler):

    def _to_otc_date(self, d: date) -> str:
        """轉換為民國年格式：2026/04/18 → 115/04/18"""
        roc_year = d.year - 1911
        return f'{roc_year}/{d.month:02d}/{d.day:02d}'

    # ── 每日收盤行情 ──────────────────────────────────────────────
    def fetch_prices(self, target_date: date) -> int:
        date_str = self._to_otc_date(target_date)
        self.logger.info(f'[OTC] 抓取收盤行情：{date_str}')

        data = self.get(PRICES_URL, params={
            'l': 'zh-tw',
            'd': date_str,
            'se': 'EW',
        })

        if not data or data.get('stat') not in ('OK', None):
            pass

        tables = data.get('tables', []) if data else []
        if not tables or not tables[0].get('data'):
            self.logger.info(f'[OTC] {date_str} 無資料（休市或尚未更新）')
            return 0

        rows = tables[0]['data']
        conn = self.get_conn()
        stock_map = self.get_stock_id_map(conn)

        records = []
        for row in rows:
            if len(row) < 9:
                continue

            code = row[0].strip()
            stock_id = stock_map.get(code)
            if stock_id is None:
                continue

            close = self.parse_number(row[2])
            if close is None:
                continue

            # OTC 漲跌欄位已含符號，如 "+1.78" 或 "-0.50"
            change = self.parse_number(row[3])
            change_pct = None
            if change is not None and close is not None:
                base = close - change
                if base and base != 0:
                    change_pct = round(change / base * 100, 2)

            records.append({
                'stock_id':   stock_id,
                'date':       target_date,
                'open':       self.parse_number(row[4]),
                'high':       self.parse_number(row[5]),
                'low':        self.parse_number(row[6]),
                'close':      close,
                'volume':     int(self.parse_number(row[8]) or 0),
                'turnover':   int(self.parse_number(row[9]) or 0) if len(row) > 9 else None,
                'change':     change,
                'change_pct': change_pct,
            })

        sql = """
            INSERT INTO daily_prices
                (stock_id, date, open, high, low, close, volume, turnover, change, change_pct)
            VALUES
                (%(stock_id)s, %(date)s, %(open)s, %(high)s, %(low)s, %(close)s,
                 %(volume)s, %(turnover)s, %(change)s, %(change_pct)s)
            ON CONFLICT (stock_id, date) DO UPDATE SET
                open       = EXCLUDED.open,
                high       = EXCLUDED.high,
                low        = EXCLUDED.low,
                close      = EXCLUDED.close,
                volume     = EXCLUDED.volume,
                turnover   = EXCLUDED.turnover,
                change     = EXCLUDED.change,
                change_pct = EXCLUDED.change_pct;
        """
        count = self.upsert(conn, sql, records)
        conn.close()
        self.logger.info(f'[OTC] 收盤行情寫入 {count} 筆')
        return count

    # ── 三大法人買賣超 ────────────────────────────────────────────
    def fetch_institutional(self, target_date: date) -> int:
        date_str = self._to_otc_date(target_date)
        self.logger.info(f'[OTC] 抓取三大法人：{date_str}')

        data = self.get(INSTITUTION_URL, params={
            'l': 'zh-tw',
            't': 'D',
            'd': date_str,
        })

        tables = data.get('tables', []) if data else []
        if not tables or not tables[0].get('data'):
            self.logger.info(f'[OTC] {date_str} 法人資料無資料（休市或尚未更新）')
            return 0

        rows = tables[0]['data']
        conn = self.get_conn()
        stock_map = self.get_stock_id_map(conn)

        records = []
        for row in rows:
            if len(row) < 24:
                continue

            code = row[0].strip()
            stock_id = stock_map.get(code)
            if stock_id is None:
                continue

            def to_shares(val):
                n = self.parse_number(val)
                return int(n // 1000) if n is not None else 0

            # 外資合計: index 8,9,10
            foreign_buy  = to_shares(row[8])
            foreign_sell = to_shares(row[9])
            foreign_net  = to_shares(row[10])
            # 投信: index 11,12,13
            trust_buy    = to_shares(row[11])
            trust_sell   = to_shares(row[12])
            trust_net    = to_shares(row[13])
            # 自營商合計: index 20,21,22
            dealer_buy   = to_shares(row[20])
            dealer_sell  = to_shares(row[21])
            dealer_net   = to_shares(row[22])

            records.append({
                'stock_id':    stock_id,
                'date':        target_date,
                'foreign_buy':  foreign_buy,
                'foreign_sell': foreign_sell,
                'foreign_net':  foreign_net,
                'trust_buy':    trust_buy,
                'trust_sell':   trust_sell,
                'trust_net':    trust_net,
                'dealer_buy':   dealer_buy,
                'dealer_sell':  dealer_sell,
                'dealer_net':   dealer_net,
                'total_net':    foreign_net + trust_net + dealer_net,
            })

        sql = """
            INSERT INTO institutional_investors
                (stock_id, date, foreign_buy, foreign_sell, foreign_net,
                 trust_buy, trust_sell, trust_net,
                 dealer_buy, dealer_sell, dealer_net, total_net)
            VALUES
                (%(stock_id)s, %(date)s, %(foreign_buy)s, %(foreign_sell)s, %(foreign_net)s,
                 %(trust_buy)s, %(trust_sell)s, %(trust_net)s,
                 %(dealer_buy)s, %(dealer_sell)s, %(dealer_net)s, %(total_net)s)
            ON CONFLICT (stock_id, date) DO UPDATE SET
                foreign_buy  = EXCLUDED.foreign_buy,
                foreign_sell = EXCLUDED.foreign_sell,
                foreign_net  = EXCLUDED.foreign_net,
                trust_buy    = EXCLUDED.trust_buy,
                trust_sell   = EXCLUDED.trust_sell,
                trust_net    = EXCLUDED.trust_net,
                dealer_buy   = EXCLUDED.dealer_buy,
                dealer_sell  = EXCLUDED.dealer_sell,
                dealer_net   = EXCLUDED.dealer_net,
                total_net    = EXCLUDED.total_net;
        """
        count = self.upsert(conn, sql, records)
        conn.close()
        self.logger.info(f'[OTC] 三大法人寫入 {count} 筆')
        return count
