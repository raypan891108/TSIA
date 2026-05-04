"""
LINE Messaging API 推播模組

push_text(message)                        — 推播純文字給管理員
push_daily_report(date_str, stock_rows)   — 推播每日日報摘要
"""
import logging
import os
import re

import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger(__name__)

_TOKEN = os.getenv('LINE_BOT_CHANNEL_ACCESS_TOKEN', '')
_USER_ID = os.getenv('LINE_BOT_USER_ID', '')
_PUSH_URL = 'https://api.line.me/v2/bot/message/push'


def push_text(message: str, user_id: str | None = None) -> bool:
    """推播文字訊息給指定 user_id（預設管理員）。回傳是否成功。"""
    target = user_id or _USER_ID
    if not target or not _TOKEN:
        logger.warning('[LINE] 未設定 USER_ID 或 TOKEN，跳過推播')
        return False

    try:
        resp = requests.post(
            _PUSH_URL,
            headers={
                'Authorization': f'Bearer {_TOKEN}',
                'Content-Type': 'application/json',
            },
            json={
                'to': target,
                'messages': [{'type': 'text', 'text': message}],
            },
            timeout=10,
        )
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.error(f'[LINE] 推播失敗：{e}')
        return False


def _score_bar(score: int) -> str:
    """將 0–10 分轉成 5 格方塊進度條，例如 8 → ████░"""
    filled = (score + 1) // 2   # ceil(score/2)，最多 5
    return '█' * filled + '░' * (5 - filled)


def _first_sentence(text: str, max_len: int = 80) -> str:
    """取第一個完整句子（到第一個句號），超過 max_len 才硬截。"""
    idx = text.find('。')
    if 0 < idx <= max_len:
        return text[:idx + 1]
    return text[:max_len]


def _parse_summary(summary: str) -> dict:
    """從 GPT summary 提取評分與展望正文。"""
    tech = re.search(r'技術面[：:]\s*(\d+)\s*/\s*10', summary)
    chip = re.search(r'籌碼面[：:]\s*(\d+)\s*/\s*10', summary)
    outlook = ''
    for line in summary.splitlines():
        line = line.strip()
        if line and not line.startswith('#') and not line.startswith('-') and not line.startswith('*'):
            outlook = _first_sentence(line)
            break
    return {
        'tech_score': tech.group(1) if tech else None,
        'chip_score': chip.group(1) if chip else None,
        'outlook': outlook,
    }


def _fmt_close(close) -> str:
    if close is None:
        return '—'
    return f'{close:,.0f}' if close >= 100 else f'{close:.1f}'


def _fmt_net(n) -> str:
    n = n or 0
    return f'+{n:,}' if n >= 0 else f'{n:,}'


def push_daily_report(date_str: str, stock_rows: list[dict]) -> bool:
    """
    推播每日日報。

    stock_rows 每筆需包含：
        stock_code, stock_name, close, change_pct,
        foreign_net, trust_net,
        summary（GPT 分析摘要文字）
    """
    if not stock_rows:
        return push_text(f'📊 TSIA 每日日報 {date_str}\n\n監控清單為空，無資料可推播。')

    # 整體摘要統計
    rises = sum(1 for r in stock_rows if (r.get('change_pct') or 0) > 0)
    falls = sum(1 for r in stock_rows if (r.get('change_pct') or 0) < 0)
    flats = len(stock_rows) - rises - falls

    lines = [
        f'📊 TSIA 每日日報 {date_str}',
        f'監控 {len(stock_rows)} 支  📈 {rises} 漲  📉 {falls} 跌  ➡️ {flats} 平',
        '',
    ]

    for r in stock_rows:
        change_pct = r.get('change_pct') or 0

        if change_pct > 0:
            emoji, sign = '📈', '+'
        elif change_pct < 0:
            emoji, sign = '📉', ''
        else:
            emoji, sign = '➡️', '±'

        lines.append(f"{emoji} {r.get('stock_name', '')}（{r.get('stock_code', '')}）")
        lines.append(f"收盤 {_fmt_close(r.get('close'))}  {sign}{abs(change_pct):.2f}%")
        lines.append(f"外資 {_fmt_net(r.get('foreign_net'))}張  投信 {_fmt_net(r.get('trust_net'))}張")

        parsed = _parse_summary(r.get('summary') or '')

        if parsed['tech_score'] or parsed['chip_score']:
            score_parts = []
            if parsed['tech_score']:
                s = int(parsed['tech_score'])
                score_parts.append(f"技術 {_score_bar(s)} {s}/10")
            if parsed['chip_score']:
                s = int(parsed['chip_score'])
                score_parts.append(f"籌碼 {_score_bar(s)} {s}/10")
            lines.append('  '.join(score_parts))

        if parsed['outlook']:
            lines.append(f"展望：{parsed['outlook']}")
        elif not r.get('summary'):
            lines.append('（暫無 GPT 報告）')

        lines.append('')

    lines.append('⚠️ 本訊息為 AI 輔助分析，不構成投資建議。')

    return push_text('\n'.join(lines))
