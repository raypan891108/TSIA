"""
ML 預測 API 端點

GET  /api/ml/status                    — 所有模型版本狀態
GET  /api/ml/predict/{stock_code}      — 單支股票預測
POST /api/ml/predict/batch             — 批次預測
GET  /api/ml/top-picks                 — 全市場掃描 Top N（1 小時快取）
GET  /api/ml/feature-importance        — 特徵重要度（v1 only）
"""
import logging
import time
from pathlib import Path
from typing import Optional

import joblib
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from api.auth import get_current_user

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/ml', tags=['ml'])

_MODELS_DIR = Path(__file__).parent.parent.parent / 'ml' / 'models'
_MODEL_PATHS = {
    1: _MODELS_DIR / 'lgbm_baseline.pkl',
    2: _MODELS_DIR / 'lgbm_v2.pkl',
    3: _MODELS_DIR / 'lgbm_v3.pkl',
    4: _MODELS_DIR / 'lgbm_v4.pkl',
    5: _MODELS_DIR / 'lgbm_v5.pkl',
    6: _MODELS_DIR / 'lgbm_v6.pkl',
    7: _MODELS_DIR / 'lgbm_v7.pkl',
}
_TRAIN_CMDS = {
    1: 'python -m ml.train',
    2: 'python -m ml.train_v2',
    3: 'python -m ml.train_v3',
    4: 'python -m ml.train_v4',
    5: 'python -m ml.train_v5',
    6: 'python -m ml.train_v6',
    7: 'python -m ml.train_v7',
}

# 簡易記憶體快取：{cache_key: (timestamp, data)}
_cache: dict = {}
_CACHE_TTL = 3600  # 1 小時


def _get_predictor():
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from ml.predict import predict_stock, predict_batch, predict_all_stocks
    return predict_stock, predict_batch, predict_all_stocks


def _model_info(version: int) -> dict:
    path = _MODEL_PATHS.get(version)
    if path is None or not path.exists():
        return {'version': version, 'trained': False, 'path': str(path) if path else None}
    try:
        artifact = joblib.load(path)
        n_features = len(artifact.get('features', []))
        return {
            'version':    version,
            'trained':    True,
            'n_features': n_features,
            'train_end':  artifact.get('train_end'),
            'path':       str(path),
        }
    except Exception as e:
        return {'version': version, 'trained': False, 'error': str(e)}


class BatchRequest(BaseModel):
    stock_codes: list[str]
    date: Optional[str] = None
    model: int = 7


@router.get('/status')
async def model_status():
    """查詢所有模型版本訓練狀態"""
    models = [_model_info(v) for v in (1, 2, 3, 4, 5, 6, 7)]
    trained = [m for m in models if m.get('trained')]
    return {
        'models':          models,
        'latest_trained':  max((m['version'] for m in trained), default=None),
        'recommended':     7,
    }


@router.get('/predict/{stock_code}')
async def predict_one(
    stock_code: str,
    date:  Optional[str] = Query(None, description='YYYY-MM-DD，不填則取最新'),
    model: int           = Query(7,    description='模型版本 1/2/3/4/5/6/7，預設 7'),
):
    """預測單支股票 3 日內漲幅超過 3% 的機率"""
    path = _MODEL_PATHS.get(model)
    if path is None or not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f'模型 v{model} 尚未訓練，請先執行：{_TRAIN_CMDS.get(model, "")}',
        )
    try:
        predict_stock, _, _ = _get_predictor()
        return predict_stock(stock_code, date, model)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f'ML 預測失敗 {stock_code} v{model}: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@router.post('/predict/batch')
async def predict_batch_endpoint(req: BatchRequest):
    """批次預測多支股票，結果依機率由高到低排序"""
    model = req.model
    path  = _MODEL_PATHS.get(model)
    if path is None or not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f'模型 v{model} 尚未訓練，請先執行：{_TRAIN_CMDS.get(model, "")}',
        )
    if not req.stock_codes:
        raise HTTPException(status_code=400, detail='stock_codes 不可為空')
    if len(req.stock_codes) > 100:
        raise HTTPException(status_code=400, detail='單次最多批次預測 100 支')
    try:
        _, predict_batch, _ = _get_predictor()
        results = predict_batch(req.stock_codes, req.date, model)
        return {'model': model, 'count': len(req.stock_codes), 'results': results}
    except Exception as e:
        logger.error(f'ML 批次預測失敗 v{model}: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/top-picks')
async def top_picks(
    model:     int           = Query(6,    description='模型版本 1/2/3/4/5/6'),
    limit:     int           = Query(20,   ge=1, le=100, description='取前 N 筆'),
    min_score: float         = Query(50.0, ge=0, le=100, description='最低分數門檻'),
    refresh:   bool          = Query(False, description='強制重新掃描（忽略快取）'),
):
    """全市場掃描，回傳評分最高的股票（結果快取 1 小時）"""
    path = _MODEL_PATHS.get(model)
    if path is None or not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f'模型 v{model} 尚未訓練，請先執行：{_TRAIN_CMDS.get(model, "")}',
        )

    cache_key = f'top_picks_v{model}'
    now = time.time()
    if not refresh and cache_key in _cache:
        ts, cached_data = _cache[cache_key]
        if now - ts < _CACHE_TTL:
            results = [r for r in cached_data if r.get('score', 0) >= min_score]
            return {
                'model':      model,
                'cached':     True,
                'cached_at':  ts,
                'total':      len(results),
                'results':    results[:limit],
            }

    try:
        _, _, predict_all = _get_predictor()
        logger.info(f'開始全市場掃描 v{model}...')
        all_results = predict_all(top_n=None, target_date=None, model_version=model)
        # 只快取成功的結果
        ok = [r for r in all_results if 'error' not in r]
        _cache[cache_key] = (now, ok)

        results = [r for r in ok if r.get('score', 0) >= min_score]
        return {
            'model':   model,
            'cached':  False,
            'total':   len(results),
            'results': results[:limit],
        }
    except Exception as e:
        logger.error(f'全市場掃描失敗 v{model}: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/feature-importance')
async def feature_importance(
    model: int = Query(7, description='模型版本（v2~v7 為 LightGBM 分支）'),
):
    """返回模型特徵重要度"""
    path = _MODEL_PATHS.get(model)
    if path is None or not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f'模型 v{model} 尚未訓練，請先執行：{_TRAIN_CMDS.get(model, "")}',
        )
    artifact = joblib.load(path)

    # v1: artifact['model']；v2/v3: artifact['lgbm_model']
    lgbm = artifact.get('lgbm_model') or artifact.get('model')
    features = artifact.get('features', [])

    importance = sorted(
        zip(features, lgbm.feature_importances_.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        'model':    model,
        'features': [
            {'feature': name, 'importance': round(score, 4)}
            for name, score in importance
        ],
    }


@router.get('/validation')
async def get_validation_report(
    model:  int = Query(7,                   description='模型版本（5/6/7），預設 7'),
    window: int = Query(20,                  description='滾動天數，預設 20'),
):
    """
    回傳指定模型版本的滾動驗證報告，包含精確率、AUC、最佳門檻、退化狀態。
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from ml.validate import compute_rolling_metrics, auto_tune_threshold, detect_degradation

    metrics     = compute_rolling_metrics(model, window)
    tune        = auto_tune_threshold(model, window)
    degradation = detect_degradation(model, window)

    return {
        'model_version': model,
        'metrics':       metrics,
        'tune':          tune,
        'degradation':   degradation,
    }


@router.get('/validation/all')
async def get_all_validation_reports(
    window: int = Query(20, description='滾動天數，預設 20'),
):
    """回傳 V5/V6/V7 三個版本的完整驗證比較報告"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from ml.validate import full_validation_report

    report = full_validation_report(window_days=window)
    return {
        'window_days': window,
        'versions':    {str(k): v for k, v in report.items()},
    }


@router.post('/validation/run')
async def run_validation_now(current_user: str = Depends(get_current_user)):
    """手動觸發一次驗證（驗證所有待處理的預測記錄）"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from ml.validate import validate_pending

    result = validate_pending()
    return result


@router.post('/validation/save-predictions')
async def save_predictions_now(current_user: str = Depends(get_current_user)):
    """手動觸發存儲今日 V5/V6/V7 預測記錄"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from ml.validate import save_daily_predictions

    result = save_daily_predictions()
    return {'status': 'ok', 'saved': result}
