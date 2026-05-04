import { client } from './client'

export interface ReportSummary {
  stock_code: string
  stock_name: string
  date: string
  model: string
  summary: string
  created_at: string
}

export interface ReportDetail extends ReportSummary {
  report: string
  usage: { prompt_tokens: number; completion_tokens: number }
}

export async function listReports(params?: {
  limit?: number
  offset?: number
  stock_code?: string
  date_from?: string
  date_to?: string
}) {
  const { data } = await client.get<{ total: number; count: number; reports: ReportSummary[] }>(
    '/api/gpt/reports', { params }
  )
  return data
}

export async function getReport(code: string, date?: string) {
  const { data } = await client.get<ReportDetail>(`/api/gpt/report/${code}`, {
    params: date ? { date } : undefined,
  })
  return data
}

export async function generateReport(code: string, date?: string) {
  const { data } = await client.post<ReportDetail>(`/api/gpt/report/${code}`, date ? { date } : {})
  return data
}
