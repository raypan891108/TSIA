# TSIA：台股智能分析平台

**T**aiwan **S**tock **I**ntelligent **A**nalysis。自動爬取台股資料、計算技術與籌碼指標、用機器學習預測短期漲幅，再搭配 GPT / FinBERT 做新聞情緒分析，最後透過網頁和 LINE 推播呈現結果。

個人專案，2026/02 開始開發。

## 功能

- **資料爬蟲**：TWSE / OTC 每日股價與三大法人、TAIFEX 外資台指期未平倉、MOPS 月營收、TDCC 籌碼集中度、個股新聞
- **指標計算**：技術指標（pandas-ta）、籌碼、基本面，以及預測用的價格標籤
- **選股 Screener**：依條件篩選股票
- **ML 預測**：LightGBM 模型預測「3 日內漲超 3%」的機率，已迭代到 v7（69 個特徵，含 FinBERT 情緒特徵），並以 Optuna 調參
- **MLOps**：每日記錄預測、3 日後驗證準確度、特徵漂移偵測（Z-score / PSI）、每週自動重訓、模型 checksum
- **新聞情緒**：OpenAI GPT 產生個股分析報告，FinBERT 計算新聞情緒分數
- **通知**：LINE Bot、Email
- **網頁介面**：K 線圖、法人買賣超、自選股、GPT 報告、ML 預測、系統狀態、使用者管理

## 系統架構

```
           ┌──────────── Nginx (80/443) ────────────┐
           │  /         /api/         /pgadmin/      │
           ▼            ▼              ▼
   frontend (React)   api (FastAPI)   pgAdmin
                        │
   scheduler (APScheduler) ──┐        │
   n8n (工作流)               ├──► PostgreSQL
                             │
                 爬蟲 / 指標 / ML / GPT / 通知
```

全部服務用 Docker Compose 編排：`postgres`、`pgadmin`、`api`、`scheduler`、`frontend`、`n8n`、`nginx`。排程器是獨立容器，和 API 分開執行。

## 技術

| 層 | 技術 |
|---|---|
| 後端 | Python 3.12、FastAPI、SQLAlchemy、APScheduler、JWT（HttpOnly Cookie） |
| 資料庫 | PostgreSQL 15 |
| ML / NLP | LightGBM、XGBoost、CatBoost、scikit-learn、Optuna、FinBERT（transformers）、OpenAI API |
| 前端 | React、TypeScript、Vite、Tailwind CSS、lightweight-charts、Recharts |
| 部署 | Docker Compose、Nginx、n8n |

## 專案結構

```
api/            FastAPI 主程式、驗證、排程、各 API router
crawler/        各資料來源的爬蟲（twse、otc、taifex、mops、news）
indicators/     技術、籌碼、基本面指標與價格標籤
screener/       選股引擎
ml/             模型訓練（train_v2 ~ v7）、預測、驗證、漂移偵測、重訓
gpt/  nlp/      GPT 分析與 FinBERT 情緒評分
notify/         LINE Bot、LINE Notify、Email
db/             資料表 migration（001–008）、ORM 模型、股票清單初始化
frontend/       React 前端
nginx/  n8n/    反向代理設定與 n8n 工作流
docs/audit/     系統審查報告（安全、架構、ML、前端、資料庫、維運）
backfill.py     歷史資料補抓腳本
scheduler_main.py  排程器容器的進入點
```

## 快速開始

**1. 設定環境變數**

```bash
cp .env.example .env
```

至少要填：`POSTGRES_USER`、`POSTGRES_PASSWORD`、`JWT_SECRET_KEY`（可用 `openssl rand -hex 32` 產生）、`ADMIN_PASSWORD`。要用 GPT 分析或 LINE 推播的話，再填 `OPENAI_API_KEY` 和 LINE 相關設定。

**2. 啟動服務**

```bash
docker compose up -d --build
```

**3. 建立資料表**（依序執行 `db/migrations/` 裡的 SQL）

```bash
for f in db/migrations/*.sql; do
  docker compose exec -T postgres psql -U "$POSTGRES_USER" -d tsia < "$f"
done
```

資料表建好後重啟 API，會依 `.env` 的 `ADMIN_USERNAME` / `ADMIN_PASSWORD` 自動建立第一個管理員帳號。

**4. 初始化股票清單並補抓歷史資料**

```bash
docker compose exec api python -m db.seed_stocks
docker compose exec api python backfill.py --start 2024-01-01
```

**5. 打開網頁**：`http://localhost`（經 Nginx），或直接連前端 `http://localhost:3000`。

## 模型訓練

```bash
python -m ml.train_v7               # 完整訓練（含 Optuna 50 次試驗）
python -m ml.train_v7 --no-optuna   # 跳過調參，速度較快
python -m ml.top_picks --top 20     # 列出今日預測前 20 名
```

v7 需要先跑過 FinBERT 評分（`python -m nlp.finbert --all`）。訓練好的 `.pkl` 不放進 repo，只保留 `ml/models/*.sha256` 作為校驗碼。

## 排程（台北時間，週一到週五）

| 時間 | 工作 |
|---|---|
| 09:00 | 股票清單更新 |
| 14:30 | 每日更新（爬蟲 + 指標 + GPT） |
| 15:30 | 爬蟲完成確認、外資台指期未平倉 |
| 16:00 | 新聞情緒評分 |
| 17:00 | 下午推播（補抓法人 + GPT + LINE） |
| 17:30 | 儲存每日預測 |
| 18:30 | 驗證 3 日前的預測、偵測模型退化 |

另外：每月 10 日爬月營收、每週五 18:00 爬籌碼集中度、每週日 02:00 重訓 v6 / v7。

## 免責聲明

本專案僅供學習與研究，預測結果不構成任何投資建議。
