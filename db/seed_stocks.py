"""
從 TWSE / OTC 抓取股票清單，篩選半導體與記憶體類股，寫入 stocks 資料表。
"""
import os
import time
import urllib.request
import psycopg2
from datetime import datetime
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# ── 目標產業關鍵字 ──────────────────────────────────────────
TARGET_INDUSTRIES = ['半導體業', '電子零組件業']

# ── DB 連線 ──────────────────────────────────────────────────
def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=os.getenv('POSTGRES_PORT', 5432),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )

# ── 抓取並解析 TWSE 股票清單 ──────────────────────────────────
def fetch_twse_stocks():
    url = 'https://isin.twse.com.tw/isin/C_public.jsp?strMode=2'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'})
    html = urllib.request.urlopen(req, timeout=30).read().decode('cp950', errors='ignore')

    stocks = []
    in_stock_section = False

    for line in html.split('<tr>'):
        if '股票' in line and 'colspan' in line:
            in_stock_section = True
            continue
        if in_stock_section and 'colspan' in line:
            break

        if not in_stock_section:
            continue

        tds = []
        for td in line.split('<td'):
            content = td.split('>', 1)[-1].split('</td>')[0].strip()
            tds.append(content)

        if len(tds) < 6:
            continue

        raw_code_name = tds[1].replace('&nbsp;', ' ').strip()
        if '　' not in raw_code_name and ' ' not in raw_code_name:
            continue

        sep = '　' if '　' in raw_code_name else ' '
        parts = raw_code_name.split(sep, 1)
        if len(parts) < 2:
            continue

        code = parts[0].strip()
        name = parts[1].strip()

        if not code.isdigit() or len(code) != 4:
            continue

        listing_date_raw = tds[3].strip()
        industry = tds[5].strip()

        if not any(ind in industry for ind in TARGET_INDUSTRIES):
            continue

        try:
            listing_date = datetime.strptime(listing_date_raw, '%Y/%m/%d').date() if listing_date_raw else None
        except ValueError:
            listing_date = None

        stocks.append({
            'stock_code': code,
            'stock_name': name,
            'market': 'TWSE',
            'industry': industry,
            'listing_date': listing_date,
        })

    return stocks

# ── 抓取並解析 OTC 股票清單 ───────────────────────────────────
def fetch_otc_stocks():
    url = 'https://isin.twse.com.tw/isin/C_public.jsp?strMode=4'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'})
    html = urllib.request.urlopen(req, timeout=30).read().decode('cp950', errors='ignore')

    stocks = []
    in_stock_section = False

    for line in html.split('<tr>'):
        if '股票' in line and 'colspan' in line:
            in_stock_section = True
            continue
        if in_stock_section and 'colspan' in line:
            break

        if not in_stock_section:
            continue

        tds = []
        for td in line.split('<td'):
            content = td.split('>', 1)[-1].split('</td>')[0].strip()
            tds.append(content)

        if len(tds) < 6:
            continue

        raw_code_name = tds[1].replace('&nbsp;', ' ').strip()
        if '　' not in raw_code_name and ' ' not in raw_code_name:
            continue

        sep = '　' if '　' in raw_code_name else ' '
        parts = raw_code_name.split(sep, 1)
        if len(parts) < 2:
            continue

        code = parts[0].strip()
        name = parts[1].strip()

        if not code.isdigit() or len(code) != 4:
            continue

        listing_date_raw = tds[3].strip()
        industry = tds[5].strip()

        if not any(ind in industry for ind in TARGET_INDUSTRIES):
            continue

        try:
            listing_date = datetime.strptime(listing_date_raw, '%Y/%m/%d').date() if listing_date_raw else None
        except ValueError:
            listing_date = None

        stocks.append({
            'stock_code': code,
            'stock_name': name,
            'market': 'OTC',
            'industry': industry,
            'listing_date': listing_date,
        })

    return stocks

# ── 寫入資料庫 ───────────────────────────────────────────────
def upsert_stocks(conn, stocks):
    sql = """
        INSERT INTO stocks (stock_code, stock_name, market, industry, listing_date, is_active, updated_at)
        VALUES (%(stock_code)s, %(stock_name)s, %(market)s, %(industry)s, %(listing_date)s, TRUE, NOW())
        ON CONFLICT (stock_code)
        DO UPDATE SET
            stock_name   = EXCLUDED.stock_name,
            industry     = EXCLUDED.industry,
            listing_date = EXCLUDED.listing_date,
            is_active    = TRUE,
            updated_at   = NOW();
    """
    with conn.cursor() as cur:
        cur.executemany(sql, stocks)
    conn.commit()

# ── 主流程 ───────────────────────────────────────────────────
def main():
    print('=' * 50)
    print('TSIA 股票清單初始化')
    print('=' * 50)

    print('\n[1/2] 抓取 TWSE 上市股票清單...')
    twse_stocks = fetch_twse_stocks()
    print(f'  → 篩選到 {len(twse_stocks)} 支半導體/記憶體上市股票')

    time.sleep(2)

    print('\n[2/2] 抓取 OTC 上櫃股票清單...')
    otc_stocks = fetch_otc_stocks()
    print(f'  → 篩選到 {len(otc_stocks)} 支半導體/記憶體上櫃股票')

    all_stocks = twse_stocks + otc_stocks
    print(f'\n合計 {len(all_stocks)} 支目標股票')

    print('\n寫入資料庫...')
    conn = get_conn()
    upsert_stocks(conn, all_stocks)
    conn.close()
    print('完成！')

    print('\n─ 上市股票（TWSE）─')
    for s in sorted(twse_stocks, key=lambda x: x['stock_code']):
        print(f"  {s['stock_code']}  {s['stock_name']:<10}  {s['industry']}")

    print('\n─ 上櫃股票（OTC）─')
    for s in sorted(otc_stocks, key=lambda x: x['stock_code']):
        print(f"  {s['stock_code']}  {s['stock_name']:<10}  {s['industry']}")

def run() -> dict:
    """供 API / 排程器呼叫，回傳寫入筆數統計"""
    twse_stocks = fetch_twse_stocks()
    time.sleep(2)
    otc_stocks = fetch_otc_stocks()
    all_stocks = twse_stocks + otc_stocks
    conn = get_conn()
    upsert_stocks(conn, all_stocks)
    conn.close()
    return {'twse': len(twse_stocks), 'otc': len(otc_stocks), 'total': len(all_stocks)}


if __name__ == '__main__':
    main()
