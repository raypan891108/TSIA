# C. ML 管線問題

[← 回總覽](./index.md)

---

## C1 🟡 v6 特徵資料不足時靜默填 0，無品質警告

**狀態：** ✅ 已完成  
**檔案：** `ml/predict.py` → `_predict_stock_v6()`、`_predict_stock_v7()`

### 問題
`pos_52w`、`high_52w_ratio` 需要至少 63 個交易日的歷史資料（`WEEKS_52_MIN = 63`）。資料不足時：
```python
df['pos_52w']        = (...).fillna(0.0)   # 靜默填 0
df['high_52w_ratio'] = (...).fillna(0.0)   # 靜默填 0
```
模型繼續執行，但這兩個特徵完全無效，結果可能失真。你在股票 6124 看到的「全部 0」就是這個問題。

### 修復方式
在回傳結果時加上資料品質旗標：
```python
history_len = len(df)
v6_data_ok  = history_len >= 63   # 是否有足夠歷史資料

result['v6_features']['data_quality'] = {
    'ok':          v6_data_ok,
    'history_days': history_len,
    'warning':     None if v6_data_ok else f'歷史資料僅 {history_len} 筆，52週特徵無效（需 ≥ 63 筆）'
}
```

前端 `V6Badge` 元件可依此旗標顯示警告樣式。

---

## C2 🟡 模型 .pkl 無 checksum / 訓練來源記錄

**狀態：** ✅ 已完成  
**檔案：** `ml/models/*.pkl`, `ml/train_v6.py`, `ml/train_v7.py`

### 問題
- 無法驗證 pkl 檔案是否被竄改
- 無法追蹤「這個模型是由哪次訓練、哪個 git commit、哪些超參數產生的」
- 多人協作時容易混淆

### 修復方式
在訓練腳本儲存 artifact 時加入元資料：
```python
import hashlib, subprocess

def get_git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
    except Exception:
        return 'unknown'

artifact['meta'] = {
    'git_commit':    get_git_commit(),
    'train_script':  'ml/train_v6.py',
    'python_version': sys.version,
    'lgbm_version':  lgb.__version__,
}

joblib.dump(artifact, MODEL_PATH)

# 儲存後計算 checksum
with open(MODEL_PATH, 'rb') as f:
    checksum = hashlib.sha256(f.read()).hexdigest()
with open(MODEL_PATH.with_suffix('.sha256'), 'w') as f:
    f.write(checksum)
```

---

## C3 🟡 特徵漂移偵測後無自動動作

**狀態：** ✅ 已完成  
**檔案：** `ml/drift.py`, `ml/predict.py`

### 問題
`drift.py` 偵測到特徵分布異常時只記錄 `logger.warning`，沒有：
- 告警通知（LINE / Email）
- 自動觸發重訓
- 降級到舊版模型的機制

### 修復方式（中期）
```python
# ml/drift.py
def check_feature_drift(df, feature_stats, alert_fn=None):
    result = _compute_drift(df, feature_stats)
    if result['has_drift']:
        logger.warning(f'特徵漂移偵測：{result["summary"]}')
        if alert_fn:
            alert_fn(f'[TSIA 漂移告警] {result["summary"]}')
    return result
```

在 `_predict_stock_v6()` 呼叫時傳入告警函式（LINE notify 或 Email）。
