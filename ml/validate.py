"""
TSIA ML 預測驗證與自動調優模組

流程：
    每日 17:30 → save_daily_predictions()  存今日預測
    每日 09:00 → validate_pending()        驗證 3 日前的預測（對照 price_labels）
               → detect_degradation()      若精確率下滑則告警
               → auto_tune_threshold()     回傳最佳決策門檻

告警門檻（20 日滾動視窗，threshold=0.65）：
    precision >= 0.55  → 正常
    precision < 0.55   → WARNING（建議觀察）
    precision < 0.45   → CRITICAL（建議重訓，推播 LINE）

CLI：
    python -m ml.validate --save              # 存今日預測（V5/V6/V7）
    python -m ml.validate --validate          # 驗證待處理預測
    python -m ml.validate --report            # 印出近 30 日驗證報告
    python -m ml.validate --tune              # 輸出各版本最佳門檻
"""
import argparse
import logging
import os
from datetime import date, timedelta
from typing import Optional

import numpy as np
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
logger = logging.getLogger(__name__)

MAINTAINED_VERSIONS = [5, 6, 7]   # 維護中的模型版本
DEFAULT_THRESHOLD   = 0.65        # 預設決策門檻
WARN_PRECISION      = 0.55        # 低於此值發出 WARNING
CRIT_PRECISION      = 0.45        # 低於此值發出 CRITICAL（建議重訓）
ROLLING_WINDOW      = 20          # 滾動驗證天數


def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 存儲預測 ──────────────────────────────────────────────────

def save_daily_predictions(
    target_date: Optional[date] = None,
    model_versions: list[int] = None,
    top_n_for_comparison: int = 50,
) -> dict:
    """
    儲存今日 V7 全市場預測 + V5/V6/V7 Top-N 股票預測至 prediction_log。

    Args:
        target_date:           預測日期，None = 今日
        model_versions:        要儲存的版本，None = [5, 6, 7]
        top_n_for_comparison:  V7 Top-N 用於 V5/V6 比較（避免跑全市場 3 次）

    Returns:
        {'v7_total': int, 'v5_n': int, 'v6_n': int}
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from ml.predict import predict_all_stocks, predict_batch

    if target_date is None:
        target_date = date.today()
    if model_versions is None:
        model_versions = MAINTAINED_VERSIONS

    results_summary = {}

    # Step 1：V7 全市場預測（主要版本）
    if 7 in model_versions:
        logger.info(f'[validate] 存儲 V7 全市場預測：{target_date}')
        try:
            v7_results = predict_all_stocks(model_version=7)
            n = _upsert_predictions(v7_results, 7, target_date)
            results_summary['v7'] = n
            logger.info(f'[validate] V7 儲存 {n} 筆')
        except Exception as e:
            logger.error(f'[validate] V7 預測失敗：{e}')
            results_summary['v7'] = 0
            v7_results = []
    else:
        v7_results = []

    # Step 2：取 V7 Top-N 股票，對 V5/V6 做比較性預測
    comparison_codes = []
    if v7_results:
        ok = [r for r in v7_results if 'error' not in r]
        top = sorted(ok, key=lambda x: x['probability'], reverse=True)[:top_n_for_comparison]
        comparison_codes = [r['stock_code'] for r in top]
    else:
        conn = _get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT s.stock_code FROM watchlist w
                    JOIN stocks s ON s.id = w.stock_id
                    WHERE s.is_active = TRUE ORDER BY w.added_at
                """)
                comparison_codes = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()

    for ver in [v for v in model_versions if v != 7]:
        logger.info(f'[validate] 存儲 V{ver} 預測（{len(comparison_codes)} 支）：{target_date}')
        try:
            results = predict_batch(comparison_codes, model_version=ver)
            n = _upsert_predictions(results, ver, target_date)
            results_summary[f'v{ver}'] = n
            logger.info(f'[validate] V{ver} 儲存 {n} 筆')
        except Exception as e:
            logger.error(f'[validate] V{ver} 預測失敗：{e}')
            results_summary[f'v{ver}'] = 0

    return results_summary


def _upsert_predictions(results: list[dict], model_version: int, pred_date: date) -> int:
    """將預測結果批次寫入 prediction_log，回傳成功筆數。"""
    ok = [r for r in results if 'error' not in r and 'stock_code' in r]
    if not ok:
        return 0

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT stock_code, id FROM stocks WHERE stock_code = ANY(%s)',
                ([r['stock_code'] for r in ok],),
            )
            code_to_id = {row[0]: row[1] for row in cur.fetchall()}

        records = []
        for r in ok:
            sid = code_to_id.get(r['stock_code'])
            if not sid:
                continue
            records.append({
                'stock_id':        sid,
                'prediction_date': pred_date,
                'model_version':   model_version,
                'probability':     round(r['probability'], 4),
                'score':           r.get('score'),
                'signal':          r.get('signal'),
            })

        if records:
            psycopg2.extras.execute_batch(
                conn.cursor(),
                """
                INSERT INTO prediction_log
                    (stock_id, prediction_date, model_version, probability, score, signal)
                VALUES
                    (%(stock_id)s, %(prediction_date)s, %(model_version)s,
                     %(probability)s, %(score)s, %(signal)s)
                ON CONFLICT (stock_id, prediction_date, model_version) DO UPDATE SET
                    probability = EXCLUDED.probability,
                    score       = EXCLUDED.score,
                    signal      = EXCLUDED.signal
                """,
                records,
                page_size=200,
            )
            conn.commit()
        return len(records)
    finally:
        conn.close()


# ── 驗證待處理預測 ────────────────────────────────────────────

def validate_pending(as_of_date: Optional[date] = None) -> dict:
    """
    找出未驗證且距今 >= 3 個交易日的預測，對照 price_labels 回填結果。

    Returns:
        {
            'validated':    int,
            'by_version':   {version: {'n': int, 'precision': float, 'threshold': float}},
            'skipped':      int,   # 尚無 price_labels 資料
        }
    """
    if as_of_date is None:
        as_of_date = date.today()

    # 驗證截止日：今日 - 3 個自然日（保守估計，實際應用交易日計算）
    cutoff = as_of_date - timedelta(days=3)

    conn = _get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            # 取待驗證的預測（有 price_labels 且尚未驗證）
            cur.execute("""
                SELECT
                    pl.id AS log_id,
                    pl.stock_id,
                    pl.prediction_date,
                    pl.model_version,
                    pl.probability,
                    lb.max_return_3d,
                    lb.label,
                    dp_t1.close AS close_t1,
                    dp_t0.close AS close_t0
                FROM prediction_log pl
                JOIN price_labels lb
                    ON lb.stock_id = pl.stock_id AND lb.date = pl.prediction_date
                LEFT JOIN daily_prices dp_t0
                    ON dp_t0.stock_id = pl.stock_id AND dp_t0.date = pl.prediction_date
                LEFT JOIN LATERAL (
                    SELECT close FROM daily_prices
                    WHERE stock_id = pl.stock_id AND date > pl.prediction_date
                    ORDER BY date ASC LIMIT 1
                ) dp_t1 ON TRUE
                WHERE pl.validated_at IS NULL
                  AND pl.prediction_date <= %s
                  AND lb.is_filled = TRUE
                  AND lb.label IS NOT NULL
                ORDER BY pl.prediction_date, pl.model_version
            """, (cutoff,))
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        logger.info('[validate] 無待驗證的預測記錄')
        return {'validated': 0, 'by_version': {}, 'skipped': 0}

    # 回填驗證結果
    updates = []
    for r in rows:
        close_t0 = float(r['close_t0'] or 0)
        close_t1 = float(r['close_t1'] or 0)
        ret_1d = (close_t1 / close_t0 - 1) if close_t0 > 0 and close_t1 > 0 else None
        updates.append({
            'log_id':              r['log_id'],
            'actual_return_1d':    round(ret_1d, 4) if ret_1d is not None else None,
            'actual_max_return_3d': float(r['max_return_3d']) if r['max_return_3d'] is not None else None,
            'actual_label':        int(r['label']) if r['label'] is not None else None,
            'validated_at':        as_of_date,
        })

    conn = _get_conn()
    try:
        psycopg2.extras.execute_batch(
            conn.cursor(),
            """
            UPDATE prediction_log SET
                actual_return_1d     = %(actual_return_1d)s,
                actual_max_return_3d = %(actual_max_return_3d)s,
                actual_label         = %(actual_label)s,
                validated_at         = %(validated_at)s
            WHERE id = %(log_id)s
            """,
            updates,
            page_size=200,
        )
        conn.commit()
    finally:
        conn.close()

    logger.info(f'[validate] 回填 {len(updates)} 筆驗證結果')

    # 計算各版本精確率（threshold=DEFAULT_THRESHOLD）
    by_version: dict = {}
    for ver in MAINTAINED_VERSIONS:
        ver_rows = [r for r in rows if r['model_version'] == ver]
        if not ver_rows:
            continue
        preds  = [r['probability'] for r in ver_rows]
        labels = [int(r['label']) for r in ver_rows if r['label'] is not None]
        if not labels:
            continue
        signals = [1 if p >= DEFAULT_THRESHOLD else 0 for p in preds[:len(labels)]]
        tp = sum(1 for s, l in zip(signals, labels) if s == 1 and l == 1)
        fp = sum(1 for s, l in zip(signals, labels) if s == 1 and l == 0)
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        by_version[ver] = {
            'n':         len(labels),
            'n_signals': sum(signals),
            'precision': round(precision, 4) if precision is not None else None,
            'threshold': DEFAULT_THRESHOLD,
        }

    return {
        'validated':  len(updates),
        'by_version': by_version,
        'skipped':    0,
    }


# ── 滾動驗證指標 ─────────────────────────────────────────────

def compute_rolling_metrics(
    model_version: int,
    window_days: int = ROLLING_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    計算最近 N 天的滾動驗證指標。

    Returns:
        {
            'model_version': int,
            'window_days':   int,
            'n_predictions': int,
            'n_signals':     int,
            'precision':     float | None,
            'recall':        float | None,
            'auc':           float | None,
            'avg_prob':      float,
            'date_range':    [str, str],
            'threshold':     float,
        }
    """
    since = date.today() - timedelta(days=window_days)
    conn = _get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT probability, actual_label, prediction_date
                FROM prediction_log
                WHERE model_version = %s
                  AND validated_at IS NOT NULL
                  AND actual_label IS NOT NULL
                  AND prediction_date >= %s
                ORDER BY prediction_date
            """, (model_version, since))
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return {
            'model_version': model_version,
            'window_days':   window_days,
            'n_predictions': 0,
            'n_signals':     0,
            'precision':     None,
            'recall':        None,
            'auc':           None,
            'avg_prob':      None,
            'date_range':    None,
            'threshold':     threshold,
        }

    probs  = np.array([float(r['probability']) for r in rows])
    labels = np.array([int(r['actual_label']) for r in rows])
    preds  = (probs >= threshold).astype(int)

    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall    = tp / (tp + fn) if (tp + fn) > 0 else None

    auc = None
    if len(np.unique(labels)) > 1:
        try:
            from sklearn.metrics import roc_auc_score
            auc = round(float(roc_auc_score(labels, probs)), 4)
        except Exception:
            pass

    dates = [str(r['prediction_date']) for r in rows]
    return {
        'model_version': model_version,
        'window_days':   window_days,
        'n_predictions': len(rows),
        'n_signals':     int(preds.sum()),
        'precision':     round(precision, 4) if precision is not None else None,
        'recall':        round(recall, 4)    if recall    is not None else None,
        'auc':           auc,
        'avg_prob':      round(float(probs.mean()), 4),
        'date_range':    [dates[0], dates[-1]],
        'threshold':     threshold,
    }


# ── 自動調整門檻 ─────────────────────────────────────────────

def auto_tune_threshold(
    model_version: int,
    window_days: int = 30,
    min_samples: int = 30,
) -> dict:
    """
    用最近 N 天的驗證資料，以 F1 最大化為目標，找出最佳決策門檻。

    Returns:
        {
            'model_version': int,
            'optimal_threshold': float,
            'best_f1':           float,
            'precision_at_opt':  float,
            'recall_at_opt':     float,
            'n_samples':         int,
            'tuned':             bool,   # False = 資料不足，使用預設值
        }
    """
    since = date.today() - timedelta(days=window_days)
    conn = _get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT probability, actual_label
                FROM prediction_log
                WHERE model_version = %s
                  AND validated_at IS NOT NULL
                  AND actual_label IS NOT NULL
                  AND prediction_date >= %s
            """, (model_version, since))
            rows = cur.fetchall()
    finally:
        conn.close()

    if len(rows) < min_samples:
        return {
            'model_version':    model_version,
            'optimal_threshold': DEFAULT_THRESHOLD,
            'best_f1':          None,
            'precision_at_opt': None,
            'recall_at_opt':    None,
            'n_samples':        len(rows),
            'tuned':            False,
            'reason':           f'資料不足 {min_samples} 筆（目前 {len(rows)} 筆）',
        }

    probs  = np.array([float(r['probability']) for r in rows])
    labels = np.array([int(r['actual_label']) for r in rows])

    best_thr, best_f1 = DEFAULT_THRESHOLD, 0.0
    best_prec, best_rec = None, None

    for thr in np.arange(0.40, 0.80, 0.01):
        preds = (probs >= thr).astype(int)
        if preds.sum() == 0:
            continue
        tp = int(np.sum((preds == 1) & (labels == 1)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        if f1 > best_f1:
            best_f1, best_thr = f1, round(float(thr), 2)
            best_prec, best_rec = round(prec, 4), round(rec, 4)

    return {
        'model_version':     model_version,
        'optimal_threshold': best_thr,
        'best_f1':           round(best_f1, 4),
        'precision_at_opt':  best_prec,
        'recall_at_opt':     best_rec,
        'n_samples':         len(rows),
        'tuned':             True,
    }


# ── 退化偵測 ─────────────────────────────────────────────────

def detect_degradation(
    model_version: int,
    window_days: int = ROLLING_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    偵測模型精確率是否退化。

    Returns:
        {
            'model_version': int,
            'level':         'ok' | 'warning' | 'critical',
            'precision':     float | None,
            'message':       str,
            'action':        str,
        }
    """
    metrics = compute_rolling_metrics(model_version, window_days, threshold)

    if metrics['n_predictions'] < 20:
        return {
            'model_version': model_version,
            'level':         'unknown',
            'precision':     None,
            'message':       f'驗證資料不足（{metrics["n_predictions"]} 筆），無法判斷',
            'action':        '繼續累積資料',
        }

    prec = metrics['precision']
    if prec is None:
        return {
            'model_version': model_version,
            'level':         'unknown',
            'precision':     None,
            'message':       '無法計算精確率（無觸發信號）',
            'action':        '調低決策門檻',
        }

    if prec >= WARN_PRECISION:
        level   = 'ok'
        message = f'模型表現正常（精確率 {prec:.1%}）'
        action  = '無需操作'
    elif prec >= CRIT_PRECISION:
        level   = 'warning'
        message = f'精確率下滑（{prec:.1%} < {WARN_PRECISION:.0%}），建議觀察'
        action  = f'考慮執行 auto_tune_threshold(v{model_version}) 調整門檻'
    else:
        level   = 'critical'
        message = f'精確率嚴重下滑（{prec:.1%} < {CRIT_PRECISION:.0%}），建議重訓'
        action  = f'執行 python -m ml.train_v{model_version} 重新訓練模型'

    return {
        'model_version': model_version,
        'level':         level,
        'precision':     prec,
        'auc':           metrics['auc'],
        'n_validated':   metrics['n_predictions'],
        'message':       message,
        'action':        action,
    }


# ── 綜合報告 ─────────────────────────────────────────────────

def full_validation_report(
    model_versions: list[int] = None,
    window_days: int = ROLLING_WINDOW,
) -> dict:
    """
    回傳所有維護版本的完整驗證報告，包含指標 + 最佳門檻 + 退化判斷。
    """
    if model_versions is None:
        model_versions = MAINTAINED_VERSIONS

    report = {}
    for ver in model_versions:
        metrics     = compute_rolling_metrics(ver, window_days)
        tune        = auto_tune_threshold(ver)
        degradation = detect_degradation(ver, window_days)
        report[ver] = {
            'metrics':     metrics,
            'tune':        tune,
            'degradation': degradation,
        }
    return report


# ── CLI ──────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='TSIA 預測驗證與自動調優')
    ap.add_argument('--save',     action='store_true', help='存今日預測（V5/V6/V7）')
    ap.add_argument('--validate', action='store_true', help='驗證待處理預測')
    ap.add_argument('--report',   action='store_true', help='印出近期驗證報告')
    ap.add_argument('--tune',     action='store_true', help='輸出各版本最佳門檻')
    ap.add_argument('--window',   type=int, default=ROLLING_WINDOW, help='滾動天數')
    args = ap.parse_args()

    if args.save:
        print('存儲今日預測...')
        result = save_daily_predictions()
        for k, v in result.items():
            print(f'  {k}: {v} 筆')

    if args.validate:
        print('驗證待處理預測...')
        result = validate_pending()
        print(f'  回填 {result["validated"]} 筆')
        for ver, m in result['by_version'].items():
            prec = m['precision']
            print(f'  V{ver}: {m["n"]} 筆驗證  精確率 {prec:.1%}' if prec else f'  V{ver}: {m["n"]} 筆驗證（無信號）')

    if args.report:
        print(f'\n近 {args.window} 日驗證報告')
        print('─' * 65)
        for ver in MAINTAINED_VERSIONS:
            d = detect_degradation(ver, args.window)
            m = compute_rolling_metrics(ver, args.window)
            status = {'ok': '✅', 'warning': '⚠️', 'critical': '🔴', 'unknown': '❓'}.get(d['level'], '？')
            print(f'{status} V{ver}  精確率 {d["precision"]:.1%}  AUC {m["auc"] or "N/A"}  '
                  f'樣本 {m["n_predictions"]}  → {d["action"]}')
        print()

    if args.tune:
        print('\n最佳決策門檻')
        print('─' * 40)
        for ver in MAINTAINED_VERSIONS:
            t = auto_tune_threshold(ver, args.window)
            if t['tuned']:
                print(f'V{ver}: {t["optimal_threshold"]}  F1={t["best_f1"]:.4f}  '
                      f'precision={t["precision_at_opt"]:.1%}  '
                      f'recall={t["recall_at_opt"]:.1%}')
            else:
                print(f'V{ver}: 預設 {DEFAULT_THRESHOLD}（{t["reason"]}）')


if __name__ == '__main__':
    main()
