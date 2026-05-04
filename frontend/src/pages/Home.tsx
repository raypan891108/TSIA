import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { client } from '../api/client'
import type { ReportSummary } from '../api/gpt'

export default function Home() {
  const { data: health } = useQuery({
    queryKey: ['health'],
    queryFn: () => client.get('/health').then((r) => r.data),
    refetchInterval: 30_000,
  })

  const { data: status } = useQuery({
    queryKey: ['crawler-status'],
    queryFn: () => client.get('/api/crawler/status').then((r) => r.data),
    refetchInterval: 60_000,
  })

  const { data: stocksData } = useQuery({
    queryKey: ['stocks-count'],
    queryFn: () => client.get('/api/stocks?limit=1').then((r) => r.data),
  })

  const { data: reportsData } = useQuery({
    queryKey: ['recent-reports'],
    queryFn: () => client.get('/api/gpt/reports?limit=5').then((r) => r.data),
  })

  return (
    <div className="p-8">
      <div className="mb-8">
        <h1 className="text-2xl font-bold text-slate-800">系統總覽</h1>
        <p className="text-slate-500 mt-1">
          {new Date().toLocaleDateString('zh-TW', {
            year: 'numeric', month: 'long', day: 'numeric', weekday: 'long',
          })}
        </p>
      </div>

      {/* 狀態卡片 */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <StatCard
          title="資料庫狀態"
          value={health?.database === 'ok' ? '正常' : '異常'}
          icon="🗄️"
          color={health?.database === 'ok' ? 'green' : 'red'}
        />
        <StatCard
          title="監控股票數"
          value={stocksData?.total?.toLocaleString() ?? '—'}
          icon="📈"
          color="blue"
        />
        <StatCard
          title="最後爬取"
          value={status?.last_date ?? '尚未執行'}
          icon="🕐"
          color="purple"
        />
        <StatCard
          title="爬蟲狀態"
          value={status?.running ? '執行中' : '閒置'}
          icon={status?.running ? '⚡' : '✅'}
          color={status?.running ? 'yellow' : 'green'}
        />
      </div>

      {/* 最近 GPT 報告 */}
      <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between">
          <h2 className="font-semibold text-slate-800">最近 GPT 分析報告</h2>
          <Link to="/reports" className="text-blue-600 hover:text-blue-800 text-sm">查看全部 →</Link>
        </div>
        <div className="divide-y divide-slate-100">
          {reportsData?.reports?.length > 0 ? (
            reportsData.reports.map((r: ReportSummary) => (
              <div key={`${r.stock_code}-${r.date}`} className="px-6 py-4 flex items-center justify-between hover:bg-slate-50">
                <div>
                  <span className="font-medium text-slate-800">{r.stock_code}</span>
                  <span className="text-slate-500 ml-2 text-sm">{r.stock_name}</span>
                </div>
                <div className="text-right">
                  <div className="text-sm text-slate-500">{r.date}</div>
                  <div className="text-xs text-slate-400 mt-0.5 max-w-xs truncate">{r.summary?.split('\n')[0]}</div>
                </div>
              </div>
            ))
          ) : (
            <div className="px-6 py-8 text-center text-slate-400">尚無報告，請先至股票查詢頁產生分析。</div>
          )}
        </div>
      </div>
    </div>
  )
}

function StatCard({ title, value, icon, color }: {
  title: string; value: string; icon: string
  color: 'green' | 'red' | 'blue' | 'purple' | 'yellow'
}) {
  const colorMap = {
    green:  'bg-green-50 text-green-700',
    red:    'bg-red-50 text-red-700',
    blue:   'bg-blue-50 text-blue-700',
    purple: 'bg-purple-50 text-purple-700',
    yellow: 'bg-yellow-50 text-yellow-700',
  }
  return (
    <div className="bg-white rounded-xl border border-slate-200 p-5">
      <div className="flex items-center justify-between mb-3">
        <span className="text-slate-500 text-sm">{title}</span>
        <span className={`text-lg px-2 py-0.5 rounded-lg ${colorMap[color]}`}>{icon}</span>
      </div>
      <div className="text-2xl font-bold text-slate-800">{value}</div>
    </div>
  )
}
