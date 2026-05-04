"""
LINE Bot 事件處理模組

支援指令：
  2330          — 查詢個股最新 GPT 報告
  監控清單       — 顯示監控清單股票列表
  今日日報       — 推播每日日報摘要
  排行           — ML 模型預測今日前 10 強
  說明 / help   — 顯示使用說明
"""
import logging
import os

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

CHANNEL_SECRET       = os.getenv('LINE_BOT_CHANNEL_SECRET', '')
CHANNEL_ACCESS_TOKEN = os.getenv('LINE_BOT_CHANNEL_ACCESS_TOKEN', '')


# ── 資料庫 ────────────────────────────────────────────────────
def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 回覆輔助 ──────────────────────────────────────────────────
def _truncate(text: str, max_len: int = 4800) -> str:
    return text if len(text) <= max_len else text[:max_len] + '\n\n（報告過長，已截斷）'


HELP_TEXT = (
    '📊 TSIA 股票分析機器人\n\n'
    '🔍 查詢個股報告\n'
    '  輸入股票代號，例如：2330\n\n'
    '📋 查看監控清單\n'
    '  輸入：監控清單\n\n'
    '📰 今日日報\n'
    '  輸入：今日日報\n\n'
    '🏆 ML 預測排行\n'
    '  輸入：排行\n\n'
    '⚠️ 本系統資訊僅供參考，不構成投資建議。'
)


# ── 查詢個股 ──────────────────────────────────────────────────
def _query_stock(stock_code: str) -> str:
    conn = _get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s.stock_name, dp.date, dp.close, dp.change_pct,
                       ii.foreign_net, ii.trust_net, ii.total_net,
                       gr.summary
                FROM stocks s
                LEFT JOIN daily_prices dp ON dp.stock_id = s.id
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = s.id AND ii.date = dp.date
                LEFT JOIN gpt_reports gr
                    ON gr.stock_id = s.id
                WHERE s.stock_code = %s AND s.is_active = TRUE
                  AND dp.date = (
                      SELECT MAX(date) FROM daily_prices WHERE stock_id = s.id
                  )
                ORDER BY dp.date DESC
                LIMIT 1
            """, (stock_code,))
            row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return f'找不到股票代號 {stock_code}，請確認代號是否正確。'

    cp = row['change_pct'] or 0
    arrow = '📈' if cp > 0 else ('📉' if cp < 0 else '➡️')
    sign  = '+' if cp > 0 else ''

    lines = [
        f'{arrow} {row["stock_name"]}（{stock_code}）',
        f'日期：{row["date"]}',
        f'收盤：{row["close"]}  {sign}{cp:.2f}%',
    ]
    if row.get('foreign_net') is not None:
        lines.append(
            f'外資 {int(row["foreign_net"]):+,}張  '
            f'投信 {int(row["trust_net"] or 0):+,}張  '
            f'法人合計 {int(row["total_net"] or 0):+,}張'
        )
    if row.get('summary'):
        lines += ['', '── GPT 分析摘要 ──', row['summary']]
    else:
        lines.append('\n（尚無 GPT 報告，請至前端產生）')

    return _truncate('\n'.join(lines))


# ── 監控清單 ──────────────────────────────────────────────────
def _query_watchlist() -> str:
    conn = _get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s.stock_code, s.stock_name, dp.close, dp.change_pct
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                LEFT JOIN daily_prices dp ON dp.stock_id = s.id
                    AND dp.date = (SELECT MAX(date) FROM daily_prices WHERE stock_id = s.id)
                WHERE w.is_active = TRUE
                ORDER BY s.stock_code
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return '監控清單目前為空，請至前端新增股票。'

    lines = [f'📋 監控清單（共 {len(rows)} 支）\n']
    for r in rows:
        cp = r['change_pct'] or 0
        arrow = '📈' if cp > 0 else ('📉' if cp < 0 else '➡️')
        sign  = '+' if cp > 0 else ''
        lines.append(f'{arrow} {r["stock_code"]} {r["stock_name"]}  {sign}{cp:.2f}%')
    return '\n'.join(lines)


# ── 今日日報 ──────────────────────────────────────────────────
def _query_daily_report() -> str:
    from notify.line_notify import push_daily_report
    conn = _get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT s.stock_code, s.stock_name, dp.date, dp.close, dp.change_pct,
                       ii.foreign_net, ii.trust_net,
                       gr.summary
                FROM watchlist w
                JOIN stocks s ON s.id = w.stock_id
                LEFT JOIN daily_prices dp ON dp.stock_id = s.id
                    AND dp.date = (SELECT MAX(date) FROM daily_prices WHERE stock_id = s.id)
                LEFT JOIN institutional_investors ii
                    ON ii.stock_id = s.id AND ii.date = dp.date
                LEFT JOIN gpt_reports gr
                    ON gr.stock_id = s.id
                    AND gr.date = dp.date
                WHERE w.is_active = TRUE
                ORDER BY s.stock_code
                LIMIT 20
            """)
            rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    if not rows:
        return '監控清單為空，無法產生日報。'

    date_str = str(rows[0]['date']) if rows else '今日'
    ok = push_daily_report(date_str, rows)
    if ok:
        return f'✅ 今日日報（{date_str}）已推播！'
    return '❌ 推播失敗，請確認 LINE Bot 設定。'


# ── ML 排行 ───────────────────────────────────────────────────
def _query_top_picks() -> str:
    try:
        from ml.top_picks import get_top_picks
        picks = get_top_picks(top_n=10)
        if not picks:
            return '無法取得 ML 預測，請確認模型是否已訓練。'
        lines = ['🏆 ML 預測今日漲幅前 10\n']
        for i, p in enumerate(picks, 1):
            lines.append(
                f'{i:2d}. {p["stock_code"]} {p.get("stock_name", ""):6s}  '
                f'{p["score"]:.1f}分  {p["signal"]}'
            )
        lines.append('\n⚠️ AI 預測僅供參考，不構成投資建議。')
        return '\n'.join(lines)
    except Exception as e:
        logger.error(f'ML 排行查詢失敗: {e}')
        return '❌ ML 預測暫時無法使用。'


# ── 主處理函數（供 FastAPI webhook 呼叫）─────────────────────
def handle_text(text: str, reply_token: str):
    """
    接收 LINE 使用者的文字訊息，回傳回覆文字。
    reply_token 用於 LINE SDK 回覆，這裡直接回傳文字供上層處理。
    """
    text = text.strip()

    # 個股查詢（4~6 碼數字）
    if text.isdigit() and 4 <= len(text) <= 6:
        return _query_stock(text)

    kw = text.lower().replace(' ', '')
    if kw in ('監控清單', 'watchlist'):
        return _query_watchlist()
    if kw in ('今日日報', '日報', 'dailyreport'):
        return _query_daily_report()
    if kw in ('排行', 'top10', 'ml排行', 'top'):
        return _query_top_picks()

    return HELP_TEXT
