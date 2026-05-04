import { client } from './client'

export interface WatchlistStock {
  stock_code: string
  stock_name: string
  market: string
  industry: string
  note: string | null
  added_at: string
  close: number | null
  change_pct: number | null
  price_date: string | null
}

export interface ChartPoint {
  date: string
  close: number
  ma5: number
  ma20: number
}

export async function listWatchlist() {
  const { data } = await client.get<{ count: number; stocks: WatchlistStock[] }>('/api/watchlist')
  return data
}

export async function getChartData(): Promise<Record<string, ChartPoint[]>> {
  const { data } = await client.get<Record<string, ChartPoint[]>>('/api/watchlist/chart-data')
  return data
}

export async function addToWatchlist(stock_code: string, note?: string) {
  const { data } = await client.post('/api/watchlist', { stock_code, note })
  return data
}

export async function removeFromWatchlist(stock_code: string) {
  const { data } = await client.delete(`/api/watchlist/${stock_code}`)
  return data
}
