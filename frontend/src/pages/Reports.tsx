import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { listReports, type ReportSummary } from '../api/gpt'

const PAGE_SIZE = 20

export default function Reports() {
  const navigate = useNavigate()
  const [search, setSearch] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [offset, setOffset] = useState(0)

  // Reset page on filter change
  const handleFilterChange = (setter: (v: string) => void) => (e: React.ChangeEvent<HTMLInputElement>) => {
    setter(e.target.value)
    setOffset(0)
  }

  const { data, isLoading } = useQuery({
    queryKey: ['reports', search, dateFrom, dateTo, offset],
    queryFn: () => listReports({
      limit: PAGE_SIZE,
      offset,
      stock_code: search || undefined,
      date_from: dateFrom || undefined,
      date_to: dateTo || undefined,
    }),
    placeholderData: (prev) => prev,
  })

  const totalPages = data ? Math.ceil(data.total / PAGE_SIZE) : 0
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1

  return (
    <div className="p-4 sm:p-6 lg:p-8">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between mb-6 gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-slate-800">GPT 分析報告</h1>
          <p className="text-slate-500 mt-1 text-sm sm:text-base">共 {data?.total ?? '—'} 份報告</p>
        </div>
        {/* 篩選列 */}
        <div className="flex gap-2 flex-wrap items-center">
          <input
            type="text"
            value={search}
            onChange={handleFilterChange(setSearch)}
            placeholder="股票代號…"
            className="w-full sm:w-36 border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
          <input
            type="date"
            value={dateFrom}
            onChange={handleFilterChange(setDateFrom)}
            className="flex-1 sm:flex-none min-w-0 border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
          <span className="text-slate-400 text-sm">～</span>
          <input
            type="date"
            value={dateTo}
            onChange={handleFilterChange(setDateTo)}
            className="flex-1 sm:flex-none min-w-0 border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
          {(search || dateFrom || dateTo) && (
            <button
              onClick={() => { setSearch(''); setDateFrom(''); setDateTo(''); setOffset(0) }}
              className="text-sm text-slate-400 hover:text-slate-600 px-2"
            >
              清除
            </button>
          )}
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 overflow-x-auto">
        {isLoading ? (
          <div className="flex justify-center py-16">
            <div className="w-8 h-8 border-4 border-blue-600 border-t-transparent rounded-full animate-spin" />
          </div>
        ) : !data?.reports.length ? (
          <div className="py-16 text-center text-slate-400">
            {search ? `找不到「${search}」的報告` : '尚無報告'}
          </div>
        ) : (
          <table className="w-full text-sm table-fixed sm:table-auto">
            <thead className="bg-slate-50 border-b border-slate-200">
              <tr>
                <Th>股票</Th>
                <Th>分析日期</Th>
                <Th className="hidden sm:table-cell">摘要</Th>
                <Th className="hidden md:table-cell">產生時間</Th>
                <Th className="w-16 sm:w-auto"></Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.reports.map((r) => (
                <ReportRow
                  key={`${r.stock_code}-${r.date}-${r.created_at}`}
                  report={r}
                  onView={() => navigate(`/stocks/${r.stock_code}?tab=gpt`)}
                />
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* 分頁 */}
      {totalPages > 1 && (
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between mt-4 text-sm gap-3">
          <span className="text-slate-500">第 {currentPage} / {totalPages} 頁</span>
          <div className="flex gap-2">
            <PageBtn label="← 上一頁" disabled={offset === 0} onClick={() => setOffset(o => o - PAGE_SIZE)} />
            <PageBtn label="下一頁 →" disabled={currentPage >= totalPages} onClick={() => setOffset(o => o + PAGE_SIZE)} />
          </div>
        </div>
      )}
    </div>
  )
}

function Th({ children, className = '' }: { children?: React.ReactNode; className?: string }) {
  return <th className={`px-3 sm:px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide ${className}`}>{children}</th>
}

function ReportRow({ report, onView }: { report: ReportSummary; onView: () => void }) {
  const firstLine = report.summary?.split('\n').find(l => l.trim()) ?? ''
  const summaryText = firstLine.replace(/^#+\s*/, '')
  return (
    <tr className="hover:bg-slate-50 transition">
      <td className="px-3 sm:px-5 py-4">
        <div className="font-semibold text-slate-800">{report.stock_code}</div>
        <div className="text-slate-400 text-xs mt-0.5">{report.stock_name}</div>
        {/* 手機版：把摘要塞在股票名稱下方 */}
        <div className="text-slate-500 text-xs mt-1 line-clamp-2 sm:hidden">{summaryText}</div>
      </td>
      <td className="px-3 sm:px-5 py-4 text-slate-600 whitespace-nowrap">{report.date}</td>
      <td className="hidden sm:table-cell px-3 sm:px-5 py-4 max-w-xs lg:max-w-sm">
        <p className="text-slate-600 truncate">{summaryText}</p>
      </td>
      <td className="hidden md:table-cell px-3 sm:px-5 py-4 text-slate-400 whitespace-nowrap">
        {new Date(report.created_at).toLocaleString('zh-TW', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' })}
      </td>
      <td className="px-3 sm:px-5 py-4 text-right">
        <button onClick={onView} className="text-blue-600 hover:text-blue-800 text-xs font-medium whitespace-nowrap">
          查看 →
        </button>
      </td>
    </tr>
  )
}

function PageBtn({ label, disabled, onClick }: { label: string; disabled: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className="px-4 py-1.5 border border-slate-300 rounded-lg text-slate-600 hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition"
    >
      {label}
    </button>
  )
}
