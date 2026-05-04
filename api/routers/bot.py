"""
LINE Bot Webhook 端點

POST /api/bot/webhook  — LINE Platform 推送事件
GET  /api/bot/status   — 確認 Webhook 設定

設定流程（開發環境需 ngrok）：
  1. ngrok http 8000
  2. 將 https://<ngrok_id>.ngrok.io/api/bot/webhook 填入 LINE Developers
"""
import hashlib
import hmac
import logging
import os

from fastapi import APIRouter, Header, HTTPException, Request
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))
logger = logging.getLogger(__name__)

router = APIRouter(prefix='/api/bot', tags=['linebot'])

_SECRET = os.getenv('LINE_BOT_CHANNEL_SECRET', '')
_TOKEN  = os.getenv('LINE_BOT_CHANNEL_ACCESS_TOKEN', '')


def _verify_signature(body: bytes, signature: str) -> bool:
    """驗證 LINE 平台的 X-Line-Signature；未設定 secret 直接拒絕。"""
    if not _SECRET:
        raise HTTPException(status_code=503, detail='LINE_BOT_CHANNEL_SECRET 未設定，無法驗證簽章')
    import base64
    digest = hmac.new(
        _SECRET.encode('utf-8'), body, hashlib.sha256
    ).digest()
    expected = base64.b64encode(digest).decode('utf-8')
    return hmac.compare_digest(expected, signature or '')


def _reply(reply_token: str, text: str):
    """呼叫 LINE Messaging API 回覆使用者"""
    import requests
    if not _TOKEN:
        logger.warning('LINE_BOT_CHANNEL_ACCESS_TOKEN 未設定，跳過回覆')
        return
    try:
        resp = requests.post(
            'https://api.line.me/v2/bot/message/reply',
            headers={
                'Authorization': f'Bearer {_TOKEN}',
                'Content-Type':  'application/json',
            },
            json={
                'replyToken': reply_token,
                'messages':   [{'type': 'text', 'text': text[:4999]}],
            },
            timeout=10,
        )
        resp.raise_for_status()
    except Exception as e:
        logger.error(f'LINE 回覆失敗: {e}')


@router.get('/status')
async def bot_status():
    """確認 LINE Bot 設定狀態"""
    return {
        'channel_secret':       '✅ 已設定' if _SECRET else '❌ 未設定',
        'channel_access_token': '✅ 已設定' if _TOKEN  else '❌ 未設定',
        'webhook_url':          'POST /api/bot/webhook',
        'hint':                 '開發環境需搭配 ngrok 使用（ngrok http 8000）',
    }


@router.post('/webhook')
async def webhook(
    request: Request,
    x_line_signature: str = Header(None, alias='X-Line-Signature'),
):
    """接收 LINE Platform 推送的 Webhook 事件"""
    body = await request.body()

    if not _verify_signature(body, x_line_signature or ''):
        raise HTTPException(status_code=400, detail='Invalid signature')

    try:
        import json
        payload = json.loads(body)
    except Exception:
        raise HTTPException(status_code=400, detail='Invalid JSON')

    from notify.line_bot import handle_text

    for event in payload.get('events', []):
        event_type = event.get('type')
        reply_token = event.get('replyToken', '')

        if event_type == 'message':
            msg = event.get('message', {})
            if msg.get('type') == 'text':
                user_text = msg.get('text', '').strip()
                logger.info(f'[BOT] 收到訊息：{user_text!r}')
                reply_text = handle_text(user_text, reply_token)
                _reply(reply_token, reply_text)

        elif event_type == 'follow':
            _reply(reply_token,
                   '歡迎使用 TSIA 台灣股票分析機器人！\n\n'
                   '輸入股票代號（如 2330）查詢最新分析\n'
                   '輸入「說明」查看所有功能')

    return {'status': 'ok'}
