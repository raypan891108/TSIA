import { client } from './client'

export interface ModelInfo {
  version: number
  trained: boolean
  n_features?: number
  train_end?: string
  path?: string
  error?: string
}

export interface MLStatusResponse {
  models: ModelInfo[]
  latest_trained: number | null
  recommended: number
}

export interface V6Features {
  pos_52w: number
  high_52w_ratio: number
  trust_net_streak: number
  foreign_net_streak: number
}

export interface V7Features {
  finbert_score: number
  finbert_score_3d: number
  finbert_pos: number
  news_vol_3d: number
  finbert_trend: number
  has_finbert_data: boolean
}

export interface BlendWeights {
  lgbm: number
  xgb: number
  cat: number
}

export interface StockPrediction {
  stock_code: string
  date: string
  probability: number
  score: number
  signal: string
  lgbm_prob?: number
  xgb_prob?: number
  cat_prob?: number
  raw_blend?: number
  blend_weights?: BlendWeights
  v6_features?: V6Features
  v7_features?: V7Features
  drift?: { has_drift: boolean; summary: string }
  error?: string
}

export interface TopPicksResponse {
  model: number
  cached: boolean
  cached_at?: number
  total: number
  results: StockPrediction[]
}

export interface FeatureImportance {
  feature: string
  importance: number
}

export const mlApi = {
  status: (): Promise<MLStatusResponse> =>
    client.get('/api/ml/status').then(r => r.data),

  predict: (code: string, model = 6, date?: string): Promise<StockPrediction> => {
    const params = new URLSearchParams({ model: String(model) })
    if (date) params.set('date', date)
    return client.get(`/api/ml/predict/${code}?${params}`).then(r => r.data)
  },

  topPicks: (model = 6, limit = 20, minScore = 50, refresh = false, signal?: AbortSignal): Promise<TopPicksResponse> => {
    const params = new URLSearchParams({
      model:     String(model),
      limit:     String(limit),
      min_score: String(minScore),
      refresh:   String(refresh),
    })
    return client.get(`/api/ml/top-picks?${params}`, { signal }).then(r => r.data)
  },

  featureImportance: (model = 1): Promise<{ model: number; features: FeatureImportance[] }> =>
    client.get(`/api/ml/feature-importance?model=${model}`).then(r => r.data),
}
