# TSIA 系統架構審查報告

**審查日期：** 2026-04-29  
**狀態同步日期：** 2026-05-08（驗證程式碼證據後同步子文件狀態）  
**系統規模：** 約 4,800+ 行 Python、400+ 行 TypeScript  
**發現問題：** 18 項（高風險 3、中風險 11、低風險 4）  
**完成度：** 17/18 已修復，1 項（E2）待人工驗證

---

## 問題總覽

| # | 類別 | 嚴重程度 | 問題摘要 | 狀態 |
|---|------|----------|----------|------|
| A1 | 安全性 | 🔴 高 | `.env` 含真實 secrets 不應進版本控制 | ✅ 已完成 |
| A2 | 安全性 | 🔴 高 | CORS 設定 `allow_origins=['*']` 全開 | ✅ 已完成 |
| A3 | 安全性 | 🔴 高 | 排程任務失敗無告警也不重試 | ✅ 已完成 |
| A4 | 安全性 | 🟡 中 | LINE Webhook 簽章驗證可被繞過 | ✅ 已完成 |
| A5 | 安全性 | 🟡 中 | JWT Token 存在 localStorage（XSS 風險） | ✅ 已完成 |
| A6 | 安全性 | 🟡 中 | JWT 有預設弱密鑰 `change-me-in-production` | ✅ 已完成 |
| B1 | 架構 | 🟡 中 | 排程器與 API 強耦合，跑在同一進程 | ✅ 已完成 |
| B2 | 架構 | 🟡 中 | 模型版本切換在同一進程，無預載機制 | ✅ 已完成 |
| B3 | 架構 | 🟡 中 | 前端 axios client 無 timeout 設定 | ✅ 已完成 |
| B4 | 架構 | 🟢 低 | Docker image 版本浮動（使用 latest） | ✅ 已完成 |
| C1 | ML 管線 | 🟡 中 | v6 特徵資料不足時靜默填 0，無品質警告 | ✅ 已完成 |
| C2 | ML 管線 | 🟡 中 | 模型 .pkl 無 checksum / 訓練來源記錄 | ✅ 已完成 |
| C3 | ML 管線 | 🟡 中 | 特徵漂移偵測後無自動動作（只有 warning） | ✅ 已完成 |
| D1 | 前端 | 🟡 中 | API client 無統一錯誤處理與重試邏輯 | ✅ 已完成 |
| D2 | 前端 | 🟢 低 | 缺乏請求取消機制（AbortController） | ✅ 已完成 |
| E1 | 資料庫 | 🟡 中 | 關鍵查詢缺 `(stock_id, date)` 複合索引 | ✅ 已完成 |
| E2 | 資料庫 | 🟡 中 | 預測 SQL 的 LATERAL Subquery 未驗證執行計畫 | ⚠️ 待驗證 |
| F1 | 維運 | 🟡 中 | 容器關閉時 `scheduler.shutdown(wait=False)` 會中斷進行中任務 | ✅ 已完成 |

---

## 建議行動順序

| 優先級 | 項目 | 預估工作量 |
|--------|------|------------|
| 立刻 | `.env` 加入 `.gitignore`，建立 `.env.example` | 30 分鐘 |
| 立刻 | CORS 改為白名單 | 15 分鐘 |
| 立刻 | LINE Webhook 強制驗證 | 1 小時 |
| 本週 | 加資料庫複合索引 | 1 小時 |
| 本週 | axios timeout + 排程重試機制 | 2 小時 |
| 本月 | 排程器拆獨立容器 | 半天 |
| 中期 | JWT 改 HttpOnly Cookie | 1 天 |
| 中期 | 監控儀表板（Prometheus + Grafana） | 2 天 |

---

## 詳細報告分類

- [A. 安全性](./A_security.md)
- [B. 架構設計](./B_architecture.md)
- [C. ML 管線](./C_ml_pipeline.md)
- [D. 前端](./D_frontend.md)
- [E. 資料庫](./E_database.md)
- [F. 維運穩定性](./F_operations.md)
