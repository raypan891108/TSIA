# A. 安全性問題

[← 回總覽](./index.md)

---

## A1 🔴 `.env` 含真實 secrets，不應進版本控制

**狀態：** ✅ 已完成  
**檔案：** `.env`

### 問題
`.env` 直接存放以下敏感資料：
- OpenAI API Key
- JWT Secret Key
- LINE Bot Token / Channel Secret
- PostgreSQL 密碼

只要這個專案被 push 到任何 Git 遠端（包含 private repo），secrets 就存在洩漏風險。GitHub 會掃描 commit 歷史。

### 修復方式
```bash
# 1. 加入 .gitignore
echo ".env" >> .gitignore

# 2. 建立範本檔（只放 key 名稱）
cp .env .env.example
# 然後手動清空 .env.example 裡的所有值
```

`.env.example` 內容範例：
```
POSTGRES_DB=
POSTGRES_USER=
POSTGRES_PASSWORD=
JWT_SECRET_KEY=
OPENAI_API_KEY=
LINE_BOT_CHANNEL_SECRET=
LINE_BOT_CHANNEL_ACCESS_TOKEN=
```

### 補充
若 `.env` 已被 commit 過，光加 `.gitignore` 無法從歷史記錄刪除，需要用 `git filter-repo` 清除。

---

## A2 🔴 CORS 設定全開

**狀態：** ✅ 已完成  
**檔案：** `api/main.py`

### 問題
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],   # 任何網域都能發跨域請求
    allow_methods=['*'],
    allow_headers=['*'],
)
```
允許任意來源呼叫 API，增加 CSRF 攻擊面，也讓惡意網站可以直接打你的資料端點。

### 修復方式
```python
ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000').split(',')

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=['GET', 'POST', 'PUT', 'DELETE'],
    allow_headers=['Authorization', 'Content-Type'],
)
```

---

## A3 🔴 排程任務失敗無告警也不重試

**狀態：** ✅ 已完成  
**檔案：** `api/scheduler.py`

### 問題
爬蟲、GPT 分析、通知等排程任務失敗時只寫 log，不重試、不告警。隔天看到的資料可能是舊的，但你不會知道。

### 修復方式
加入重試裝飾器：
```python
import time

def with_retry(fn, retries=3, delay=60):
    def wrapper(*args, **kwargs):
        for attempt in range(retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                logger.error(f'[第 {attempt+1} 次失敗] {fn.__name__}: {e}')
                if attempt < retries - 1:
                    time.sleep(delay * (2 ** attempt))  # exponential backoff
                else:
                    # 最後一次失敗才發告警
                    send_failure_alert(fn.__name__, str(e))
    return wrapper
```

---

## A4 🟡 LINE Webhook 簽章驗證可被繞過

**狀態：** ✅ 已完成  
**檔案：** `api/routers/bot.py`

### 問題
`_verify_signature()` 在 `LINE_BOT_CHANNEL_SECRET` 未設定時回傳 `True`，任何人可以偽造 LINE Webhook 訊息觸發通知或操作。

### 修復方式
```python
def _verify_signature(body: bytes, signature: str) -> bool:
    secret = os.getenv('LINE_BOT_CHANNEL_SECRET')
    if not secret:
        raise HTTPException(status_code=503, detail='LINE Bot 未設定，無法驗證簽章')
    # ... 原本的 HMAC 驗證邏輯
```

---

## A5 🟡 JWT Token 存在 localStorage（XSS 風險）

**狀態：** ✅ 已完成  
**檔案：** `frontend/src/context/AuthContext.tsx`

### 問題
```typescript
localStorage.setItem('token', data.access_token)
```
localStorage 可被任何 JavaScript 讀取。若網站存在 XSS 漏洞（例如第三方套件被污染），攻擊者可以直接竊取 Token。

### 修復方式（中期）
改用 HttpOnly Cookie，讓後端設定：
```python
# api/routers/auth.py
response.set_cookie(
    key='access_token',
    value=token,
    httponly=True,
    secure=True,          # 只在 HTTPS 傳送
    samesite='strict',
    max_age=3600,
)
```
前端不需要手動帶 Token，瀏覽器自動處理。

---

## A6 🟡 JWT 有預設弱密鑰

**狀態：** ✅ 已完成  
**檔案：** `api/auth.py`

### 問題
```python
SECRET_KEY = os.getenv('JWT_SECRET_KEY', 'change-me-in-production')
```
環境變數未設定時使用已知字串作為密鑰，攻擊者可偽造任意 Token。

### 修復方式
```python
SECRET_KEY = os.getenv('JWT_SECRET_KEY')
if not SECRET_KEY:
    raise RuntimeError('環境變數 JWT_SECRET_KEY 未設定，拒絕啟動')
```
