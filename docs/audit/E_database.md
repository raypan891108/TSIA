# E. 資料庫問題

[← 回總覽](./index.md)

---

## E1 🟡 關鍵查詢缺 `(stock_id, date)` 複合索引

**狀態：** ✅ 已完成  
**檔案：** `db/migrations/003_add_composite_indexes.sql`

### 問題
ML 訓練 SQL 和預測 API 大量使用以下模式：
```sql
WHERE stock_id = $1 AND date = $2
-- 或
WHERE stock_id = $1 ORDER BY date DESC LIMIT N
```
目前只有單欄位索引（`idx_daily_prices_date`、`idx_institutional_investors_date`），查詢需掃描更多資料列。

### 修復方式
新增 migration 檔案 `db/migrations/004_add_composite_indexes.sql`：
```sql
-- 每個 JOIN 最頻繁的組合
CREATE INDEX IF NOT EXISTS idx_daily_prices_stock_date
    ON daily_prices(stock_id, date DESC);

CREATE INDEX IF NOT EXISTS idx_technical_indicators_stock_date
    ON technical_indicators(stock_id, date DESC);

CREATE INDEX IF NOT EXISTS idx_institutional_investors_stock_date
    ON institutional_investors(stock_id, date DESC);

CREATE INDEX IF NOT EXISTS idx_price_labels_stock_date
    ON price_labels(stock_id, date);

CREATE INDEX IF NOT EXISTS idx_news_sentiment_stock_date
    ON news_sentiment(stock_id, date DESC);

CREATE INDEX IF NOT EXISTS idx_monthly_revenue_stock_year_month
    ON monthly_revenue(stock_id, year DESC, month DESC);
```

預期效果：預測 SQL 從全表掃描降為 Index Scan，查詢時間可能從秒級降到毫秒級。

---

## E2 🟡 預測 SQL 的 LATERAL Subquery 未驗證執行計畫

**狀態：** ⚠️ 待驗證（人工執行 `EXPLAIN ANALYZE`，索引 E1 完成後即可進行）  
**檔案：** `ml/predict.py` → `_predict_stock_v4/v5/v6/v7()`

### 問題
v4 以後的預測 SQL 包含 5 個 LATERAL JOIN（月營收、新聞情緒、大股東、期貨 OI 等），尚未用 `EXPLAIN ANALYZE` 驗證執行計畫，在資料量增加後可能出現效能問題。

### 驗證方式
在 psql 中對預測 SQL 加上 `EXPLAIN (ANALYZE, BUFFERS)` 前綴執行：
```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT ... FROM technical_indicators ti
JOIN stocks s ON s.id = ti.stock_id
LEFT JOIN LATERAL (...) mr ON TRUE
...
WHERE s.stock_code = '2330'
ORDER BY ti.date DESC LIMIT 270;
```

重點觀察：
- `Seq Scan` → 應改為 `Index Scan`
- `rows=` 估計值是否接近實際值
- `Buffers: shared hit` 是否合理

### 處理時機
建議在索引（E1）加完後再驗證，效果更明顯。
