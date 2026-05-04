import { client } from './client'

export interface CrawlerStatus {
  running: boolean
  last_run: string | null
  last_date: string | null
  results: Record<string, string | number>
  errors: string[]
}

export async function getCrawlerStatus() {
  const { data } = await client.get<CrawlerStatus>('/api/crawler/status')
  return data
}

export async function triggerDaily(date?: string) {
  const { data } = await client.post('/api/crawler/daily', { date })
  return data
}

export async function triggerBackfill(start_date: string, end_date?: string) {
  const { data } = await client.post('/api/crawler/backfill', { start_date, end_date })
  return data
}

export async function updateStocks() {
  const { data } = await client.post('/api/crawler/stocks')
  return data
}
