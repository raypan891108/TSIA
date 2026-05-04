"""
GPT 股票分析模組

載入個股最新技術指標、籌碼資料，組建 Prompt，呼叫 OpenAI API，
並將報告存入 gpt_reports 資料表。
"""
import os
import logging
from datetime import date, timedelta
from typing import Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger(__name__)

GPT_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o')
LABEL_THRESHOLD = 0.03


def get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def load_stock_context(conn, stock_code: str) -> Optional[dict]:
    """
    載入單一股票的最新資料快照（價格 + 技術指標 + 法人 + 標籤統計）。
    回傳 dict，若股票不存在則回傳 None。
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        # 股票基本資料
        cur.execute("""
            SELECT id, stock_code, stock_name, market, industry
            FROM stocks
            WHERE stock_code = %s AND is_active = TRUE
        """, (stock_code,))
        stock = cur.fetchone()
        if not stock:
            return None

        stock_id = stock['id']

        # 最新 5 日股價
        cur.execute("""
            SELECT date, open, high, low, close, volume, change, change_pct
            FROM daily_prices
            WHERE stock_id = %s
            ORDER BY date DESC
            LIMIT 5
        """, (stock_id,))
        prices = cur.fetchall()
        if not prices:
            return None

        # 最新技術指標
        cur.execute("""
            SELECT *
            FROM technical_indicators
            WHERE stock_id = %s
            ORDER BY date DESC
            LIMIT 1
        """, (stock_id,))
        ti = cur.fetchone()

        # 最近 5 日法人資料
        cur.execute("""
            SELECT date, foreign_net, trust_net, dealer_net, total_net
            FROM institutional_investors
            WHERE stock_id = %s
            ORDER BY date DESC
            LIMIT 5
        """, (stock_id,))
        inst = cur.fetchall()

        # price_labels 統計（近 60 筆已填資料）
        cur.execute("""
            SELECT
                COUNT(*)                              AS total,
                COUNT(*) FILTER (WHERE label = 1)     AS positive,
                ROUND(AVG(max_return_3d) * 100, 2)    AS avg_return_pct
            FROM (
                SELECT label, max_return_3d
                FROM price_labels
                WHERE stock_id = %s AND is_filled = TRUE
                ORDER BY date DESC
                LIMIT 60
            ) sub
        """, (stock_id,))
        label_stats = cur.fetchone()

    return {
        'stock': dict(stock),
        'prices': [dict(r) for r in prices],
        'ti': dict(ti) if ti else {},
        'inst': [dict(r) for r in inst],
        'label_stats': dict(label_stats) if label_stats else {},
    }


def _ti_signal(ti: dict) -> str:
    """將技術指標原始數值預計算成可讀信號摘要，大幅降低 prompt token 數。"""
    def fmt(v, d=2):
        return f'{v:.{d}f}' if v is not None else 'N/A'

    # 均線趨勢
    ma5s  = ti.get('ma5_slope') or 0
    ma20s = ti.get('ma20_slope') or 0
    pma20 = ti.get('price_to_ma20') or 1
    if ma5s > 0 and ma20s > 0 and pma20 > 1:
        ma_trend = '多頭排列'
    elif ma5s < 0 and ma20s < 0 and pma20 < 1:
        ma_trend = '空頭排列'
    else:
        ma_trend = '整理中'

    # RSI
    rsi = ti.get('rsi14')
    if rsi is not None:
        rsi_label = '超買' if rsi > 70 else ('超賣' if rsi < 30 else '正常')
        rsi_str = f'{fmt(rsi)}（{rsi_label}）'
    else:
        rsi_str = 'N/A'

    # MACD
    hist = ti.get('macd_hist') or 0
    macd_str = f'Hist={fmt(hist,4)}（{"金叉多方" if hist > 0 else "死叉空方"}）'

    # KD
    k = ti.get('k_value') or 50
    d = ti.get('d_value') or 50
    if k > 80:
        kd_label = '超買區'
    elif k < 20:
        kd_label = '超賣區'
    elif k > d:
        kd_label = 'K>D 黃金交叉'
    else:
        kd_label = 'K<D 死亡交叉'
    kd_str = f'K={fmt(k,1)} D={fmt(d,1)}（{kd_label}）'

    # 布林
    bb_pos = ti.get('bb_position') or 0.5
    if bb_pos > 0.8:
        bb_label = '近上軌'
    elif bb_pos < 0.2:
        bb_label = '近下軌'
    else:
        bb_label = '中軌附近'
    bb_str = f'位置={fmt(bb_pos,3)}（{bb_label}），寬度={fmt(ti.get("bb_width"),4)}'

    # 量比
    vr = ti.get('volume_ratio') or 1
    vr_label = '爆量' if vr > 2 else ('縮量' if vr < 0.5 else '量能正常')
    vr_str = f'{fmt(vr,2)}x（{vr_label}）'

    return (
        f'  均線：{ma_trend}（MA5斜率={fmt(ma5s,4)}，價格/MA20={fmt(pma20,4)}）\n'
        f'  RSI14：{rsi_str}\n'
        f'  MACD：{macd_str}\n'
        f'  KD：{kd_str}\n'
        f'  布林：{bb_str}\n'
        f'  成交量比：{vr_str}'
    )


def build_prompt(ctx: dict) -> str:
    """根據資料快照組建分析 Prompt（精簡版，減少 token 消耗）"""
    s      = ctx['stock']
    prices = ctx['prices']
    ti     = ctx['ti']
    inst   = ctx['inst']
    ls     = ctx['label_stats']

    # ── 近 3 日行情（原 5 日，縮減節省 token）──
    price_lines = '\n'.join(
        f"  {r['date']}  收{r['close']}  漲跌{r['change_pct']:+.2f}%  量{int(r['volume'] or 0):,}"
        for r in prices[:3]
    )

    # ── 技術指標：預計算信號而非原始數值 ──
    ti_summary = _ti_signal(ti)

    # ── 法人：近 3 日合計欄 ──
    inst_lines = '\n'.join(
        f"  {r['date']}  外資{r['foreign_net']:+,}  投信{r['trust_net']:+,}  合計{r['total_net']:+,}張"
        for r in inst[:3]
    ) if inst else '  無資料'

    # ── 歷史勝率 ──
    if ls.get('total') and int(ls['total']) > 0:
        win_rate    = round(int(ls['positive']) / int(ls['total']) * 100, 1)
        label_block = (f"近60筆勝率{win_rate}%（{ls['positive']}/{ls['total']}），"
                       f"均3日最大漲幅{ls['avg_return_pct']}%")
    else:
        label_block = '歷史標籤資料不足'

    prompt = f"""你是台股技術分析師，請對 {s['stock_code']} {s['stock_name']}（{s['market']}，{s['industry']}）進行分析。

【近3日行情】
{price_lines}

【技術指標摘要】（{ti.get('date', 'N/A')}）
{ti_summary}

【近3日三大法人買賣超（張）】
{inst_lines}

【短線歷史勝率（近60日）】{label_block}

請依格式輸出（繁體中文）：

## 技術面分析
（均線排列、RSI超買/超賣、MACD動能、KD交叉、布林通道位置）

## 籌碼面分析
（三大法人近期動向與意涵）

## 短線展望（3日）
（評估未來3日漲幅≥3%的機率與理由）

## 關鍵支撐與壓力
（支撐與壓力價位）

## 操作建議
（短線進出場策略，含風險提示）

## 總結評分
- 技術面：X / 10
- 籌碼面：X / 10
- 短線3日評分：X / 10

> 本報告僅供參考，不構成投資建議。
"""
    return prompt


def save_report(conn, stock_id: int, report_date: date,
                report: str, summary: str,
                prompt_tokens: int, completion_tokens: int) -> int:
    """將報告 upsert 至 gpt_reports"""
    sql = """
        INSERT INTO gpt_reports
            (stock_id, date, model, prompt_tokens, completion_tokens, report, summary)
        VALUES
            (%(stock_id)s, %(date)s, %(model)s,
             %(prompt_tokens)s, %(completion_tokens)s,
             %(report)s, %(summary)s)
        ON CONFLICT (stock_id, date)
        DO UPDATE SET
            model             = EXCLUDED.model,
            prompt_tokens     = EXCLUDED.prompt_tokens,
            completion_tokens = EXCLUDED.completion_tokens,
            report            = EXCLUDED.report,
            summary           = EXCLUDED.summary;
    """
    with conn.cursor() as cur:
        cur.execute(sql, {
            'stock_id': stock_id,
            'date': report_date,
            'model': GPT_MODEL,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'report': report,
            'summary': summary,
        })
    conn.commit()
    return 1


def extract_summary(report: str, max_len: int = 300) -> str:
    """從完整報告中擷取「總結評分」段落作為摘要"""
    lines = report.split('\n')
    in_summary = False
    summary_lines = []
    for line in lines:
        if '## 總結評分' in line or '## 短線展望' in line:
            in_summary = True
        if in_summary:
            summary_lines.append(line)
        if in_summary and len('\n'.join(summary_lines)) >= max_len:
            break
    return '\n'.join(summary_lines)[:max_len] if summary_lines else report[:max_len]


def analyze(stock_code: str, target_date: Optional[date] = None,
            conn=None) -> dict:
    """
    分析單一股票，回傳：
      {stock_code, stock_name, date, report, summary, tokens}
    """
    close_conn = conn is None
    if conn is None:
        conn = get_conn()

    try:
        ctx = load_stock_context(conn, stock_code)
        if ctx is None:
            raise ValueError(f'股票代號 {stock_code} 不存在或已下市')

        report_date = target_date or ctx['prices'][0]['date']
        prompt = build_prompt(ctx)

        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {'role': 'system', 'content': '你是專業的台灣股市技術分析師，回答使用繁體中文。'},
                {'role': 'user', 'content': prompt},
            ],
            temperature=0.3,
            max_tokens=2000,
        )

        report = response.choices[0].message.content
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        summary = extract_summary(report)

        save_report(
            conn,
            stock_id=ctx['stock']['id'],
            report_date=report_date,
            report=report,
            summary=summary,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        logger.info(
            f'[GPT] {stock_code} {ctx["stock"]["stock_name"]} '
            f'tokens={prompt_tokens}+{completion_tokens}'
        )

        return {
            'stock_code': stock_code,
            'stock_name': ctx['stock']['stock_name'],
            'date': str(report_date),
            'report': report,
            'summary': summary,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
        }

    finally:
        if close_conn:
            conn.close()


def get_saved_report(stock_code: str, target_date: Optional[date] = None) -> Optional[dict]:
    """從資料庫讀取已儲存的報告"""
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if target_date:
                cur.execute("""
                    SELECT gr.*, s.stock_code, s.stock_name
                    FROM gpt_reports gr
                    JOIN stocks s ON s.id = gr.stock_id
                    WHERE s.stock_code = %s AND gr.date = %s
                """, (stock_code, target_date))
            else:
                cur.execute("""
                    SELECT gr.*, s.stock_code, s.stock_name
                    FROM gpt_reports gr
                    JOIN stocks s ON s.id = gr.stock_id
                    WHERE s.stock_code = %s
                    ORDER BY gr.date DESC
                    LIMIT 1
                """, (stock_code,))
            row = cur.fetchone()
            return dict(row) if row else None
    finally:
        conn.close()
