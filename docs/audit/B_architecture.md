# B. 架構設計問題

[← 回總覽](./index.md)

---

## B1 🟡 排程器與 API 強耦合，跑在同一進程

**狀態：** ✅ 已完成  
**檔案：** `api/scheduler.py`, `api/main.py`, `scheduler_main.py`, `docker-compose.yml`

### 問題
APScheduler 直接在 FastAPI 進程內啟動，import 爬蟲、GPT、通知模組。問題：
- 爬蟲卡死 → API 響應變慢
- GPT 呼叫超時 → 排程佔用 worker
- 排程炸掉 → API 可能無法啟動
- 無法獨立擴展（爬蟲需要更多資源時，要整個 API 一起擴）

### 修復方向（本月）
拆成獨立的排程容器：

```yaml
# docker-compose.yml 新增
scheduler:
  build:
    context: .
    dockerfile: Dockerfile.api
  command: python -m scheduler.main   # 獨立入口點
  env_file: .env
  environment:
    POSTGRES_HOST: postgres
  depends_on:
    postgres:
      condition: service_healthy
```

---

## B2 🟡 模型版本切換在同一進程，無預載機制

**狀態：** ✅ 已完成  
**檔案：** `ml/predict.py`, `api/routers/ml.py`, `api/main.py`

### 問題
每次呼叫不同版本模型時，`_load_artifact()` 才去 `joblib.load()`，第一次呼叫會有明顯延遲（pkl 檔案從磁碟讀取）。六個版本模型都在同一個 Python 進程的 `_artifacts` dict 中共享記憶體。

### 修復方式
啟動時預先載入最新版本：
```python
# api/main.py
@app.on_event('startup')
async def preload_model():
    try:
        from ml.predict import _load_artifact
        _load_artifact(6)   # 預載最新版本
        logger.info('模型 v6 預載完成')
    except FileNotFoundError:
        logger.warning('模型 v6 尚未訓練，跳過預載')
```

---

## B3 🟡 前端 axios client 無 timeout 設定

**狀態：** ✅ 已完成  
**檔案：** `frontend/src/api/client.ts`

### 問題
```typescript
export const client = axios.create({ baseURL: BASE_URL })
// 無 timeout → GPT 分析等慢端點可能讓前端無限等待
```

### 修復方式
```typescript
export const client = axios.create({
  baseURL: BASE_URL,
  timeout: 30000,   // 30 秒
})
```

GPT 分析端點可能需要更長時間，可以在呼叫時個別覆寫：
```typescript
client.get('/api/gpt/analyze', { timeout: 120000 })
```

---

## B4 🟢 Docker image 版本浮動

**狀態：** ✅ 已完成  
**檔案：** `docker-compose.yml`

### 問題
```yaml
postgres:  image: postgres:15-alpine       # 小版本可能升級
pgadmin:   image: dpage/pgadmin4:latest    # latest 隨時變
n8n:       image: n8nio/n8n:latest         # latest 隨時變
```
每次 `docker compose pull` 可能拉到不同版本，造成環境不一致或意外升級。

### 修復方式
```yaml
postgres:  image: postgres:15.6-alpine
pgadmin:   image: dpage/pgadmin4:8.5
n8n:       image: n8nio/n8n:1.40.0
```
固定版本後，升級需要主動修改並測試。
