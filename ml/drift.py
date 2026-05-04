"""
TSIA ML 特徵漂移偵測模組

比較當前預測資料的特徵分佈與訓練時的基線統計，
偵測是否有顯著漂移（distributional shift）。

使用方式：
    from ml.drift import check_feature_drift
    import joblib
    artifact = joblib.load('ml/models/lgbm_v5.pkl')
    alerts = check_feature_drift(current_df, artifact['feature_stats'])
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Z-score 門檻：當前均值與訓練均值相差超過 N 個標準差即視為漂移
Z_THRESHOLD = 3.0

# PSI 門檻（Population Stability Index）
PSI_SLIGHT   = 0.10   # 輕微漂移
PSI_MODERATE = 0.20   # 顯著漂移（需關注）
PSI_SEVERE   = 0.25   # 嚴重漂移（建議重新訓練）



def check_feature_drift(
    current_df: pd.DataFrame,
    feature_stats: dict,
    z_threshold: float = Z_THRESHOLD,
    use_psi: bool = True,
    alert_fn=None,
) -> dict:
    """
    比較當前資料與訓練基線，回傳漂移報告。

    Args:
        current_df:    包含特徵欄位的 DataFrame（近期預測資料，建議 >= 30 筆）
        feature_stats: artifact['feature_stats']，來自 train_v5 的訓練集統計
        z_threshold:   均值 z-score 超過此值視為漂移
        use_psi:       是否同時計算 PSI

    Returns:
        {
            'has_drift': bool,
            'drifted_features': list[str],
            'details': {feature: {z_score, psi, status}},
            'summary': str,
        }
    """
    if not feature_stats:
        return {'has_drift': False, 'drifted_features': [], 'details': {}, 'summary': '無基線統計'}

    min_rows = 10
    n_rows = len(current_df)
    if n_rows < min_rows:
        logger.warning(f'[drift] 資料不足 {min_rows} 筆（{n_rows} 筆），漂移偵測略過')
        return {'has_drift': False, 'drifted_features': [], 'details': {},
                'summary': f'資料不足（{n_rows} 筆）'}

    details = {}
    drifted = []

    for feat, baseline in feature_stats.items():
        if feat not in current_df.columns:
            continue
        col = current_df[feat].dropna()
        if len(col) < min_rows:
            continue

        curr_mean = float(col.mean())
        curr_std  = float(col.std())
        base_mean = baseline['mean']
        base_std  = max(baseline['std'], 1e-8)

        z_score = abs(curr_mean - base_mean) / base_std

        psi = 0.0
        if use_psi:
            try:
                # 用訓練集 p10/p25/p50/p75/p90 作為分桶邊界（6 桶）
                # 各桶在訓練集的期望比例：[0.10, 0.15, 0.25, 0.25, 0.15, 0.10]
                q_keys   = ['p10', 'p25', 'p50', 'p75', 'p90']
                q_levels = [0.10,  0.25,  0.50,  0.75,  0.90]
                q_vals = [baseline[k] for k in q_keys if k in baseline]
                if len(q_vals) == len(q_keys):
                    edges = [-np.inf] + q_vals + [np.inf]
                    # 各桶期望比例 = diff([0, p10, p25, p50, p75, p90, 1])
                    expected_p = np.diff([0.0] + q_levels + [1.0])
                    curr_arr   = col.values
                    curr_counts, _ = np.histogram(curr_arr, bins=edges)
                    n = len(curr_arr)
                    actual_p = np.where(curr_counts / n == 0, 1e-4, curr_counts / n)
                    expected_p = np.where(expected_p == 0, 1e-4, expected_p)
                    psi = float(np.sum((actual_p - expected_p) * np.log(actual_p / expected_p)))
            except Exception:
                psi = 0.0

        # 判斷漂移狀態
        if z_score > z_threshold or psi >= PSI_SEVERE:
            status = 'SEVERE'
            drifted.append(feat)
        elif z_score > z_threshold * 0.7 or psi >= PSI_MODERATE:
            status = 'MODERATE'
            drifted.append(feat)
        elif psi >= PSI_SLIGHT:
            status = 'SLIGHT'
        else:
            status = 'OK'

        details[feat] = {
            'curr_mean':  round(curr_mean, 4),
            'base_mean':  round(base_mean, 4),
            'z_score':    round(z_score, 3),
            'psi':        round(psi, 4),
            'status':     status,
        }

    severe_feats   = [f for f, d in details.items() if d['status'] == 'SEVERE']
    moderate_feats = [f for f, d in details.items() if d['status'] == 'MODERATE']
    has_drift = len(severe_feats) > 0 or len(moderate_feats) >= 3

    if severe_feats:
        summary = f'⚠️ 嚴重漂移 {len(severe_feats)} 個特徵：{severe_feats[:5]}'
    elif moderate_feats:
        summary = f'⚠️ 中度漂移 {len(moderate_feats)} 個特徵：{moderate_feats[:5]}'
    else:
        summary = f'✅ 分佈正常（{len(details)} 個特徵已檢查）'

    if has_drift:
        logger.warning(f'[drift] {summary}，建議檢查資料管線或考慮重訓')
        if alert_fn:
            try:
                alert_fn(f'[TSIA 漂移告警] {summary}')
            except Exception as e:
                logger.error(f'[drift] 告警推播失敗：{e}')
    else:
        logger.info(f'[drift] {summary}')

    return {
        'has_drift':        has_drift,
        'drifted_features': drifted,
        'details':          details,
        'summary':          summary,
    }


def report_drift(drift_result: dict) -> None:
    """列印漂移報告至 stdout"""
    print(f'\n{"─"*65}')
    print(f'【特徵漂移報告】{drift_result["summary"]}')
    if drift_result['drifted_features']:
        print(f'{"特徵":<35} {"Z-Score":>10} {"PSI":>8} {"狀態":>10}')
        print('─' * 65)
        for feat, d in drift_result['details'].items():
            if d['status'] in ('SEVERE', 'MODERATE'):
                print(f'{feat:<35} {d["z_score"]:>10.3f} {d["psi"]:>8.4f} {d["status"]:>10}')
    print()
