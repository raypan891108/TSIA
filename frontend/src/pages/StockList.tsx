import { useState, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { listStocks, listIndustries, type Stock } from '../api/stocks'

const MARKETS = ['', 'TWSE', 'OTC']
const PAGE_SIZE = 50

function useDebounce<T>(value: T, delay = 300): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(t)
  }, [value, delay])
  return debounced
}

export default function StockList() {
  const navigate = useNavigate()
  const [q, setQ] = useState('')
  const [market, setMarket] = useState('')
  const [industry, setIndustry] = useState('')
  const [offset, setOffset] = useState(0)

  const debouncedQ = useDebounce(q, 300)

  const { data: industriesData } = useQuery({
    queryKey: ['industries'],
    queryFn: listIndustries,
    staleTime: Infinity,
  })

  // 重置分頁
  useEffect(() => { setOffset(0) }, [debouncedQ, market, industry])

  const { data, isLoading, isFetching } = useQuery({
    queryKey: ['stocks', debouncedQ, market, industry, offset],
    queryFn: () => listStocks({
      q: debouncedQ || undefined,
      market: market || undefined,
      industry: industry || undefined,
      limit: PAGE_SIZE,
      offset,
    }),
    placeholderData: (prev) => prev,
  })

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    // 輸入 4~6 位純數字按 Enter → 直接跳個股頁
    if (e.key === 'Enter' && /^\d{4,6}$/.test(q.trim())) {
      navigate(`/stocks/${q.trim()}`)
    }
  }

  const totalPages = data ? Math.ceil(data.total / PAGE_SIZE) : 0
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1

  return (
    <div className="p-8">
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-800">股票查詢</h1>
        <p className="text-slate-500 mt-1">共 {data?.total?.toLocaleString() ?? '—'} 支股票</p>
      </div>

      {/* 搜尋列 */}
      <div className="flex gap-3 mb-6 flex-wrap">
        {/* 主搜尋框 */}
        <div className="relative flex-1 min-w-56 max-w-xs">
          <svg className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
          </svg>
          <input
            type="text"
            value={q}
            onChange={e => setQ(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="代號或名稱，如 2330 / 台積電"
            autoFocus
            className="w-full pl-9 pr-4 py-2 border border-slate-300 rounded-lg text-sm
                       focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          />
          {q && (
            <button
              onClick={() => setQ('')}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600"
            >
              ✕
            </button>
          )}
        </div>

        {/* 市場下拉 */}
        <select
          value={market}
          onChange={e => setMarket(e.target.value)}
          className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 bg-white"
        >
          {MARKETS.map(m => <option key={m} value={m}>{m || '全部市場'}</option>)}
        </select>

        {/* 產業篩選 */}
        <select
          value={industry}
          onChange={e => setIndustry(e.target.value)}
          className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 bg-white"
        >
          <option value="">全部產業</option>
          {industriesData?.industries.map(ind => (
            <option key={ind} value={ind}>{ind}</option>
          ))}
        </select>
      </div>

      {/* 搜尋提示 */}
      {/^\d{4,6}$/.test(q.trim()) && (
        <div className="mb-4 text-sm text-blue-600">
          按 <kbd className="px-1.5 py-0.5 bg-slate-100 border border-slate-300 rounded text-xs font-mono">Enter</kbd> 直接前往 {q.trim()} 個股詳情
        </div>
      )}

      {/* 表格 */}
      <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        {isLoading ? (
          <div className="flex justify-center py-16">
            <div className="w-8 h-8 border-4 border-blue-600 border-t-transparent rounded-full animate-spin" />
          </div>
        ) : !data?.stocks.length ? (
          <div className="py-16 text-center text-slate-400">
            {q ? `找不到「${q}」的相關股票` : '找不到符合條件的股票'}
          </div>
        ) : (
          <table className="w-full text-sm">
            <thead className="bg-slate-50 border-b border-slate-200">
              <tr>
                <Th>代號</Th>
                <Th>名稱</Th>
                <Th>市場</Th>
                <Th>產業</Th>
                <Th>掛牌日期</Th>
                <Th></Th>
              </tr>
            </thead>
            <tbody className={`divide-y divide-slate-100 transition-opacity ${isFetching ? 'opacity-60' : ''}`}>
              {data.stocks.map((s) => (
                <StockRow key={s.stock_code} stock={s} highlight={q} onClick={() => navigate(`/stocks/${s.stock_code}`)} />
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* 分頁 */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between mt-4 text-sm">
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

function highlight(text: string, keyword: string) {
  if (!keyword) return <>{text}</>
  const idx = text.toLowerCase().indexOf(keyword.toLowerCase())
  if (idx === -1) return <>{text}</>
  return (
    <>
      {text.slice(0, idx)}
      <mark className="bg-yellow-200 text-slate-900 rounded-sm px-0.5">{text.slice(idx, idx + keyword.length)}</mark>
      {text.slice(idx + keyword.length)}
    </>
  )
}

function Th({ children }: { children?: React.ReactNode }) {
  return <th className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide">{children}</th>
}

function StockRow({ stock, highlight: kw, onClick }: { stock: Stock; highlight: string; onClick: () => void }) {
  return (
    <tr className="hover:bg-slate-50 transition cursor-pointer" onClick={onClick}>
      <td className="px-5 py-3 font-semibold text-blue-700">{highlight(stock.stock_code, kw)}</td>
      <td className="px-5 py-3 text-slate-800">{highlight(stock.stock_name, kw)}</td>
      <td className="px-5 py-3">
        <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
          stock.market === 'TWSE' ? 'bg-blue-100 text-blue-700' : 'bg-green-100 text-green-700'
        }`}>{stock.market}</span>
      </td>
      <td className="px-5 py-3 text-slate-500">{stock.industry}</td>
      <td className="px-5 py-3 text-slate-400">{stock.listing_date}</td>
      <td className="px-5 py-3 text-blue-600 text-xs font-medium">詳情 →</td>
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
