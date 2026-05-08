# F. 維運穩定性問題

[← 回總覽](./index.md)

---

## F1 🟡 容器關閉時排程器不等待進行中的任務

**狀態：** ✅ 已完成  
**檔案：** `scheduler_main.py`, `docker-compose.yml`

### 問題
```python
_scheduler.shutdown(wait=False)   # 不等待執行中任務完成
```
當容器收到 SIGTERM（重啟、部署、`docker compose down`）時，進行中的爬蟲、GPT 分析、DB 寫入會被強制中斷，可能造成：
- 資料寫到一半（部分股票有資料，其他沒有）
- GPT 分析結果遺失
- DB 連線未正常關閉

### 修復方式
```python
# api/main.py
@app.on_event('shutdown')
async def shutdown_event():
    logger.info('收到關閉訊號，等待排程任務完成（最多 30 秒）...')
    _scheduler.shutdown(wait=True)   # 等待進行中任務
    logger.info('排程器已正常關閉')
```

同時在 `docker-compose.yml` 加上關閉超時：
```yaml
api:
  stop_grace_period: 35s   # 給 wait=True 足夠時間
```

---

## F2 🟢（待補充）監控與告警

**狀態：** 待處理  

### 目前缺乏的監控項目
| 指標 | 影響 |
|------|------|
| API 響應時間 P95/P99 | 不知道哪個端點變慢 |
| 資料庫連線池使用率 | 連線耗盡時才發現 |
| 模型預測時間 | 無法偵測效能退化 |
| 爬蟲成功/失敗率 | 資料品質無法保證 |
| 排程任務執行狀態 | 失敗只能靠 log 發現 |

### 中期建議
最小成本方案：在 `scheduler.py` 的每個任務結束時，寫一筆狀態到 DB 的 `scheduler_runs` 表，並加一個 `/api/health/scheduler` 端點讓 n8n 定期檢查並告警。

長期方案：接入 Prometheus + Grafana（有現成的 FastAPI middleware）。
