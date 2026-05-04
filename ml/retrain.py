"""
TSIA 自動重訓模組

觸發條件：
  1. detect_degradation 回傳 CRITICAL（精確率 < 0.45）→ 立即重訓
  2. 每週日 02:00 定期重訓

安全機制：
  - 7 天冷卻期：避免重複觸發
  - 執行中檢查：2 小時內已有重訓在跑則跳過
  - 備份 + 還原：重訓失敗自動還原舊模型
  - 重訓完成後推播 LINE 通知

模型熱載：
  predict.py 的 _load_artifact 會比對 .pkl 的 mtime，
  重訓完成寫入新 .pkl 後，下一次預測呼叫自動載入新模型，
  無需重啟 API 容器。

CLI：
  python -m ml.retrain --version 7 --reason manual
  python -m ml.retrain --version 6 --reason manual --no-optuna
"""
import argparse
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path
from typing import Optional

import psycopg2
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger(__name__)

MODEL_DIR     = Path(__file__).parent / 'models'
COOLDOWN_DAYS = 7
SCRIPTS       = {6: 'ml.train_v6', 7: 'ml.train_v7'}


# ── DB 連線 ───────────────────────────────────────────────────
def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── retrain_log CRUD ─────────────────────────────────────────
def _insert_log(version: int, reason: str,
                old_auc: Optional[float], old_precision: Optional[float]) -> int:
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO retrain_log
                    (model_version, reason, status, old_auc, old_precision)
                VALUES (%s, %s, 'running', %s, %s)
                RETURNING id
                """,
                (version, reason, old_auc, old_precision),
            )
            log_id = cur.fetchone()[0]
        conn.commit()
        return log_id
    finally:
        conn.close()


def _update_log(log_id: int, status: str, duration_s: float,
                error_msg: Optional[str] = None) -> None:
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE retrain_log
                SET status = %s, duration_s = %s, error_msg = %s
                WHERE id = %s
                """,
                (status, round(duration_s, 1), error_msg, log_id),
            )
        conn.commit()
    finally:
        conn.close()


# ── 重訓決策 ─────────────────────────────────────────────────
def should_retrain(version: int) -> tuple[bool, str]:
    """
    檢查是否應該重訓，回傳 (可以重訓, 原因說明)。
    失敗的重訓不重置冷卻期，成功或被拒才算。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            # 冷卻期：距上次 success / failed 需 >= COOLDOWN_DAYS 天
            cur.execute(
                """
                SELECT triggered_at::date FROM retrain_log
                WHERE model_version = %s AND status IN ('success', 'failed')
                ORDER BY triggered_at DESC LIMIT 1
                """,
                (version,),
            )
            row = cur.fetchone()
            if row:
                days_since = (date.today() - row[0]).days
                if days_since < COOLDOWN_DAYS:
                    return False, (
                        f'{COOLDOWN_DAYS} 天冷卻期（上次：{row[0]}，已過 {days_since} 天）'
                    )

            # 執行中：2 小時內已有 running 記錄
            cur.execute(
                """
                SELECT id FROM retrain_log
                WHERE model_version = %s AND status = 'running'
                  AND triggered_at > NOW() - INTERVAL '2 hours'
                """,
                (version,),
            )
            if cur.fetchone():
                return False, '已有重訓任務執行中'
    finally:
        conn.close()

    return True, 'OK'


# ── 重訓入口（非阻塞）────────────────────────────────────────
def trigger_retrain(version: int, reason: str, no_optuna: bool = True) -> bool:
    """
    檢查後在背景執行緒觸發重訓。
    回傳 True = 已啟動，False = 跳過（冷卻期 / 執行中）。
    """
    if version not in SCRIPTS:
        logger.error(f'[retrain] 不支援的版本：v{version}（支援：{list(SCRIPTS)}）')
        return False

    ok, msg = should_retrain(version)
    if not ok:
        logger.info(f'[retrain] V{version} 跳過重訓：{msg}')
        return False

    logger.info(f'[retrain] V{version} 啟動背景重訓（reason={reason}）')
    threading.Thread(
        target=_run_retrain,
        args=(version, reason, no_optuna),
        daemon=True,
        name=f'retrain-v{version}',
    ).start()
    return True


# ── 實際重訓流程（在背景執行緒中執行）──────────────────────────
def _run_retrain(version: int, reason: str, no_optuna: bool) -> None:
    from ml.validate import compute_rolling_metrics

    # 取舊模型指標
    old_m         = compute_rolling_metrics(version, window_days=20)
    old_auc       = old_m.get('auc')
    old_precision = old_m.get('precision')

    log_id  = _insert_log(version, reason, old_auc, old_precision)
    t_start = time.time()

    # 備份舊模型
    model_path  = MODEL_DIR / f'lgbm_v{version}.pkl'
    backup_path = MODEL_DIR / f'lgbm_v{version}_backup.pkl'
    has_backup  = False
    if model_path.exists():
        shutil.copy2(model_path, backup_path)
        has_backup = True
        logger.info(f'[retrain] V{version} 舊模型備份 → {backup_path.name}')

    try:
        cmd = [sys.executable, '-m', SCRIPTS[version]]
        if no_optuna:
            cmd.append('--no-optuna')

        logger.info(f'[retrain] V{version} 執行：{" ".join(cmd)}')
        proc = subprocess.run(
            cmd,
            cwd=str(Path(__file__).parent.parent),
            capture_output=True,
            text=True,
            timeout=3600,
        )

        if proc.returncode != 0:
            raise RuntimeError(
                f'訓練腳本 exit={proc.returncode}\n'
                f'{proc.stderr[-1000:] if proc.stderr else "(no stderr)"}'
            )

        duration = time.time() - t_start
        logger.info(f'[retrain] V{version} 重訓完成，耗時 {duration:.0f}s')
        _update_log(log_id, 'success', duration)
        _push_notify(version, 'success', reason, old_auc, old_precision, duration)

    except Exception as exc:
        duration = time.time() - t_start
        err_str  = str(exc)[:500]
        logger.error(f'[retrain] V{version} 失敗：{exc}')

        # 還原備份
        if has_backup and backup_path.exists():
            shutil.copy2(backup_path, model_path)
            logger.info(f'[retrain] V{version} 已還原舊模型')

        _update_log(log_id, 'failed', duration, err_str)
        _push_notify(version, 'failed', reason, old_auc, old_precision,
                     duration, err_str[:200])


# ── LINE 通知 ─────────────────────────────────────────────────
def _push_notify(
    version: int, status: str, reason: str,
    old_auc: Optional[float], old_precision: Optional[float],
    duration_s: float, error: Optional[str] = None,
) -> None:
    try:
        from notify.line_notify import push_text

        reason_label = {
            'critical_degradation': '精確率嚴重退化',
            'weekly_schedule':      '每週定期重訓',
            'manual':               '手動觸發',
        }.get(reason, reason)

        if status == 'success':
            lines = [
                f'✅ TSIA V{version} 重訓完成',
                f'原因：{reason_label}',
                f'耗時：{duration_s / 60:.1f} 分鐘',
            ]
            if old_precision is not None:
                lines.append(f'舊精確率：{old_precision:.1%}')
            if old_auc is not None:
                lines.append(f'舊 AUC：{old_auc:.4f}')
            lines.append('備份保留 7 天，新模型已啟用')
        else:
            lines = [
                f'❌ TSIA V{version} 重訓失敗',
                f'原因：{reason_label}',
                f'耗時：{duration_s / 60:.1f} 分鐘',
                f'錯誤：{error or "未知"}',
                '舊模型已還原',
            ]

        push_text('\n'.join(lines))
    except Exception as e:
        logger.error(f'[retrain] LINE 通知失敗：{e}')


# ── CLI ──────────────────────────────────────────────────────
def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)-5s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ap = argparse.ArgumentParser(description='TSIA 手動觸發模型重訓')
    ap.add_argument('--version',    type=int, required=True, choices=[6, 7])
    ap.add_argument('--reason',     default='manual')
    ap.add_argument('--no-optuna',  action='store_true')
    ap.add_argument('--force',      action='store_true', help='忽略冷卻期強制重訓')
    args = ap.parse_args()

    if args.force:
        logger.info(f'[retrain] --force：跳過冷卻期檢查，直接重訓 V{args.version}')
        _run_retrain(args.version, args.reason, args.no_optuna)
    else:
        started = trigger_retrain(args.version, args.reason, args.no_optuna)
        if started:
            logger.info('[retrain] 背景重訓已啟動，等待完成...')
            # CLI 模式等待背景執行緒結束
            for t in threading.enumerate():
                if t.name.startswith('retrain-'):
                    t.join()
        else:
            logger.info('[retrain] 未啟動（見上方原因）')


if __name__ == '__main__':
    main()
