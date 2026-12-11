# TSIA 前端

TSIA 的網頁介面，使用 React + TypeScript + Vite + Tailwind CSS。

## 頁面

| 路徑 | 頁面 |
|---|---|
| `/login` | 登入 |
| `/` | 首頁 |
| `/stocks`、`/stocks/:code` | 股票列表、個股詳情（K 線、均線、法人買賣超、GPT 報告） |
| `/watchlist` | 自選股 |
| `/reports` | 分析報告 |
| `/ml` | ML 預測 |
| `/status` | 系統與排程狀態 |
| `/admin/users` | 使用者管理（限管理員） |

## 開發

```bash
npm install
npm run dev      # 開發伺服器
npm run build    # 型別檢查並打包到 dist/
```

API 位址由環境變數 `VITE_API_URL` 設定（預設 `http://localhost:8000`）。完整系統的啟動方式請看根目錄的 [README](../README.md)。
