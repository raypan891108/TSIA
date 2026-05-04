"""
歷史資料補抓腳本
從 2020-01-02 補抓至今所有交易日的 TWSE + OTC 股價與三大法人資料。

用法：
    python3 backfill.py                        # 補抓全部（2020-01-02 至今）
    python3 backfill.py --start 2024-01-01     # 指定起始日
    python3 backfill.py --start 2024-01-01 --end 2024-12-31  # 指定起訖
    python3 backfill.py --prices-only          # 只補股價
    python3 backfill.py --inst-only            # 只補法人
"""
import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta

from crawler import TwseCrawler, OtcCrawler

DEFAULT_START = date(2020, 1, 2)


def date_range(start: date, end: date):
    """產生起訖日期之間每天的 date 物件"""
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def load_progress(path: str) -> date | None:
    """讀取上次中斷的進度（儲存最後完成的日期）"""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return datetime.strptime(f.read().strip(), '%Y-%m-%d').date()
    except Exception:
        return None


def save_progress(path: str, d: date):
    with open(path, 'w') as f:
        f.write(d.strftime('%Y-%m-%d'))


def main():
    parser = argparse.ArgumentParser(description='TSIA 歷史資料補抓')
    parser.add_argument('--start', type=str, help='起始日期 YYYY-MM-DD')
    parser.add_argument('--end',   type=str, help='結束日期 YYYY-MM-DD（預設今日）')
    parser.add_argument('--prices-only', action='store_true', help='只補股價')
    parser.add_argument('--inst-only',   action='store_true', help='只補法人')
    parser.add_argument('--resume',      action='store_true', help='從上次中斷處繼續')
    args = parser.parse_args()

    end_date = datetime.strptime(args.end, '%Y-%m-%d').date() if args.end else date.today()

    progress_file = os.path.join(os.path.dirname(__file__), '.backfill_progress')

    if args.resume and (last := load_progress(progress_file)):
        start_date = last + timedelta(days=1)
        print(f'從上次中斷處繼續：{start_date}')
    elif args.start:
        start_date = datetime.strptime(args.start, '%Y-%m-%d').date()
    else:
        start_date = DEFAULT_START

    print('=' * 55)
    print(f'  TSIA 歷史資料補抓')
    print(f'  期間：{start_date} ～ {end_date}')
    mode = '股價 + 法人'
    if args.prices_only:
        mode = '僅股價'
    elif args.inst_only:
        mode = '僅法人'
    print(f'  模式：{mode}')
    print('=' * 55)

    twse = TwseCrawler()
    otc  = OtcCrawler()

    all_dates = list(date_range(start_date, end_date))
    total = len(all_dates)
    done  = 0
    skip  = 0

    for i, d in enumerate(all_dates, 1):
        # 週六(5)、週日(6) 跳過
        if d.weekday() >= 5:
            skip += 1
            continue

        print(f'\n[{i}/{total}] {d}', end='  ', flush=True)

        day_written = 0

        if not args.inst_only:
            n = twse.fetch_prices(d)
            day_written += n
            if n > 0:
                n2 = otc.fetch_prices(d)
                day_written += n2

        if not args.prices_only:
            n = twse.fetch_institutional(d)
            day_written += n
            if n > 0:
                n2 = otc.fetch_institutional(d)
                day_written += n2

        if day_written == 0:
            print('（休市，跳過）', end='')
        else:
            done += 1
            print(f'寫入 {day_written} 筆', end='')

        save_progress(progress_file, d)

    print(f'\n\n{"=" * 55}')
    print(f'補抓完成！')
    print(f'  交易日處理：{done} 天')
    print(f'  週末跳過：  {skip} 天')
    print(f'{"=" * 55}')


if __name__ == '__main__':
    main()
