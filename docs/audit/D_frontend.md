# D. 前端問題

[← 回總覽](./index.md)

---

## D1 🟡 API client 無統一錯誤處理與重試邏輯

**狀態：** 待處理  
**檔案：** `frontend/src/api/client.ts`

### 問題
目前攔截器只處理 401（自動登出），其他錯誤（500、503、網路斷線）由各頁面自行 try-catch，導致：
- 錯誤訊息格式不一致（有的顯示 axios 原始錯誤，有的是自訂文字）
- 沒有重試邏輯，暫時性的網路問題直接顯示錯誤給使用者

### 修復方式
```typescript
// client.ts 加入統一錯誤攔截
client.interceptors.response.use(
  res => res,
  async (error: AxiosError) => {
    const status = error.response?.status

    if (status === 401) {
      localStorage.removeItem('token')
      window.location.href = '/login'
      return Promise.reject(error)
    }

    // 503 / 網路錯誤：最多重試 2 次
    const config = error.config as any
    if (!config._retry && (!status || status >= 500)) {
      config._retry = (config._retry ?? 0) + 1
      if (config._retry <= 2) {
        await new Promise(r => setTimeout(r, 1000 * config._retry))
        return client(config)
      }
    }

    // 統一錯誤格式
    const message = (error.response?.data as any)?.detail ?? error.message
    return Promise.reject(new Error(message))
  }
)
```

---

## D2 🟢 缺乏請求取消機制

**狀態：** 待處理  
**檔案：** `frontend/src/pages/MLPrediction.tsx`, `frontend/src/pages/StockDetail.tsx`

### 問題
使用者快速切換頁面或重複點擊時，舊的請求仍在執行，可能：
- 造成競態條件（舊請求的結果覆蓋新請求）
- 浪費後端資源（特別是 GPT 分析這種慢請求）

### 修復方式
在 `useEffect` 或 mutation 中使用 AbortController：
```typescript
useEffect(() => {
  const controller = new AbortController()

  mlApi.topPicks(model, limit, minScore, false, controller.signal)
    .then(setData)
    .catch(err => {
      if (err.name !== 'AbortError') setError(String(err))
    })

  return () => controller.abort()   // 組件卸載或依賴變更時取消
}, [model, minScore, limit])
```

`@tanstack/react-query` 本身支援 `signal`，可在 `queryFn` 中直接傳入。
