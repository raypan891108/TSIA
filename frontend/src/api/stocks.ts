import { client } from './client'

export interface Stock {
  stock_code: string
  stock_name: string
  market: string
  industry: string
  listing_date: string
}

export interface StockDetail {
  stock: Stock & { id: number; is_active: boolean }
  latest_price: {
    date: string; open: number; high: number; low: number
    close: number; volume: number; change: number; change_pct: number
  } | null
  latest_indicators: {
    date: string; ma5: number; ma20: number; ma60: number
    rsi14: number; macd: number; macd_signal: number; macd_hist: number
    k_value: number; d_value: number; bb_position: number; volume_ratio: number
  } | null
  latest_institutional: {
    date: string; foreign_net: number; trust_net: number
    dealer_net: number; total_net: number
  } | null
}

export interface PriceRow {
  date: string; open: number; high: number; low: number
  close: number; volume: number; change: number; change_pct: number
}

export interface InstitutionalRow {
  date: string
  foreign_buy: number; foreign_sell: number; foreign_net: number
  trust_buy: number; trust_sell: number; trust_net: number
  dealer_buy: number; dealer_sell: number; dealer_net: number
  total_net: number
}

export interface IndicatorRow {
  date: string; ma5: number; ma20: number; ma60: number
  rsi14: number; macd: number; macd_signal: number; macd_hist: number
  k_value: number; d_value: number; bb_position: number
  volume_ratio: number; atr14?: number
}

export interface NewsRow {
  date: string
  title: string
  source: string | null
  url: string | null
  created_at: string
}

export async function listIndustries() {
  const { data } = await client.get<{ industries: string[] }>('/api/stocks/industries')
  return data
}

export async function listStocks(params?: {
  q?: string; market?: string; industry?: string; limit?: number; offset?: number
}) {
  const { data } = await client.get<{ total: number; limit: number; offset: number; stocks: Stock[] }>(
    '/api/stocks', { params }
  )
  return data
}

export async function getStock(code: string) {
  const { data } = await client.get<StockDetail>(`/api/stocks/${code}`)
  return data
}

export async function getPrices(code: string, params?: {
  limit?: number; start_date?: string; end_date?: string
}) {
  const { data } = await client.get<{ stock_code: string; count: number; prices: PriceRow[] }>(
    `/api/stocks/${code}/prices`, { params }
  )
  return data
}

export async function getIndicators(code: string, limit = 60) {
  const { data } = await client.get<{ stock_code: string; count: number; indicators: IndicatorRow[] }>(
    `/api/stocks/${code}/indicators`, { params: { limit } }
  )
  return data
}

export async function getInstitutional(code: string, limit = 20) {
  const { data } = await client.get<{ stock_code: string; count: number; institutional: InstitutionalRow[] }>(
    `/api/stocks/${code}/institutional`, { params: { limit } }
  )
  return data
}

export async function getNews(code: string, limit = 20) {
  const { data } = await client.get<{ stock_code: string; count: number; news: NewsRow[] }>(
    `/api/stocks/${code}/news`, { params: { limit } }
  )
  return data
}
