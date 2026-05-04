"""
單日爬蟲測試：抓取指定日期的 TWSE + OTC 資料
"""
import sys
from datetime import date
from crawler import TwseCrawler, OtcCrawler

# 測試日期（最近一個交易日）
TEST_DATE = date(2026, 4, 16)

def main():
    print('=' * 50)
    print(f'爬蟲測試：{TEST_DATE}')
    print('=' * 50)

    twse = TwseCrawler()
    otc = OtcCrawler()

    print('\n▶ TWSE 收盤行情')
    n = twse.fetch_prices(TEST_DATE)
    print(f'  寫入 {n} 筆')

    print('\n▶ TWSE 三大法人')
    n = twse.fetch_institutional(TEST_DATE)
    print(f'  寫入 {n} 筆')

    print('\n▶ OTC 收盤行情')
    n = otc.fetch_prices(TEST_DATE)
    print(f'  寫入 {n} 筆')

    print('\n▶ OTC 三大法人')
    n = otc.fetch_institutional(TEST_DATE)
    print(f'  寫入 {n} 筆')

    print('\n完成！')

if __name__ == '__main__':
    main()
