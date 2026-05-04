import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import {
  listWatchlist, getChartData, addToWatchlist, removeFromWatchlist,
  type WatchlistStock, type ChartPoint,
} from '../api/watchlist'
import { generateReport } from '../api/gpt'
import MiniMAChart from '../components/MiniMAChart'

export default function Watchlist() {
  const qc = useQueryClient()
  const navigate = useNavigate()
  const [addCode, setAddCode] = useState('')
  const [addNote, setAddNote] = useState('')
  const [msg, setMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)
  const [batchState, setBatchState] = useState<{
    running: boolean; done: number; total: number; errors: number
  } | null>(null)

  const { data, isLoading } = useQuery({
    queryKey: ['watchlist'],
    queryFn: listWatchlist,
    staleTime: 60_000,
  })

  const { data: chartData, isLoading: chartLoading } = useQuery({
    queryKey: ['watchlist-chart'],
    queryFn: getChartData,
    staleTime: 300_000,
    enabled: (data?.count ?? 0) > 0,
  })

  const flash = (type: 'ok' | 'err', text: string) => {
    setMsg({ type, text })
    setTimeout(() => setMsg(null), 4000)
  }

  const add = useMutation({
    mutationFn: () => addToWatchlist(addCode.trim(), addNote.trim() || undefined),
    onSuccess: (d) => {
      flash('ok', d.message)
      setAddCode('')
      setAddNote('')
      qc.invalidateQueries({ queryKey: ['watchlist'] })
      qc.invalidateQueries({ queryKey: ['watchlist-chart'] })
    },
    onError: (e: any) => flash('err', e.response?.data?.detail ?? '新增失敗'),
  })

  const remove = useMutation({
    mutationFn: (code: string) => removeFromWatchlist(code),
    onSuccess: (d) => {
      flash('ok', d.message)
      qc.invalidateQueries({ queryKey: ['watchlist'] })
      qc.invalidateQueries({ queryKey: ['watchlist-chart'] })
    },
    onError: (e: any) => flash('err', e.response?.data?.detail ?? '移除失敗'),
  })

  const runBatchGenerate = async () => {
    if (!data?.stocks.length || batchState?.running) return
    const stocks = data.stocks
    setBatchState({ running: true, done: 0, total: stocks.length, errors: 0 })
    let errors = 0
    for (let i = 0; i < stocks.length; i++) {
      try { await generateReport(stocks[i].stock_code) } catch { errors++ }
      setBatchState({ running: true, done: i + 1, total: stocks.length, errors })
    }
    setBatchState({ running: false, done: stocks.length, total: stocks.length, errors })
    setTimeout(() => setBatchState(null), 6000)
  }

  const handleAdd = (e: React.FormEvent) => {
    e.preventDefault()
    if (!addCode.trim()) return
    add.mutate()
  }

  return (
    <div className="p-6 max-w-6xl mx-auto">

      {/* Header */}
      <div className="flex items-start justify-between mb-6 flex-wrap gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-800">監控清單</h1>
          <p className="text-slate-500 mt-1 text-sm">
            每日 GPT 分析對象，共{' '}
            <span className="font-semibold text-slate-700">{data?.count ?? '—'}</span> 支
            <span className="text-xs ml-2 text-slate-400">（建議上限 50 支）</span>
          </p>
        </div>

        {data?.stocks.length ? (
          <div className="flex flex-col items-end gap-1">
            <button
              onClick={runBatchGenerate}
              disabled={batchState?.running}
              className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-medium rounded-lg transition"
            >
              {batchState?.running
                ? <><div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" /> 分析中…</>
                : '一鍵產生全部分析'}
            </button>
            {batchState && (
              <div className={`text-xs ${
                batchState.running ? 'text-slate-500'
                : batchState.errors > 0 ? 'text-yellow-600' : 'text-green-600'
              }`}>
                {batchState.running
                  ? `進度 ${batchState.done} / ${batchState.total}`
                  : batchState.errors > 0
                    ? `完成，${batchState.errors} 支失敗`
                    : `全部完成（${batchState.total} 支）`}
              </div>
            )}
          </div>
        ) : null}
      </div>

      {/* Flash */}
      {msg && (
        <div className={`mb-5 px-4 py-3 rounded-lg text-sm ${
          msg.type === 'ok'
            ? 'bg-green-50 text-green-700 border border-green-200'
            : 'bg-red-50 text-red-700 border border-red-200'
        }`}>{msg.text}</div>
      )}

      {/* 新增股票 */}
      <form onSubmit={handleAdd} className="bg-white rounded-xl border border-slate-200 p-5 mb-6">
        <h2 className="font-semibold text-slate-700 mb-4">新增股票</h2>
        <div className="flex gap-3 flex-wrap">
          <input
            type="text"
            value={addCode}
            onChange={e => setAddCode(e.target.value)}
            placeholder="股票代號，例如 2330"
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 w-44"
            maxLength={6}
          />
          <input
            type="text"
            value={addNote}
            onChange={e => setAddNote(e.target.value)}
            placeholder="備註（選填）"
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 flex-1 min-w-36"
          />
          <button
            type="submit"
            disabled={!addCode.trim() || add.isPending}
            className="px-5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-medium rounded-lg transition"
          >
            {add.isPending ? '加入中…' : '加入清單'}
          </button>
        </div>
      </form>

      {/* 卡片網格 */}
      {isLoading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="bg-white rounded-xl border border-slate-200 h-48 animate-pulse" />
          ))}
        </div>
      ) : !data?.stocks.length ? (
        <div className="bg-white rounded-xl border border-slate-200 py-16 text-center text-slate-400">
          <div className="text-3xl mb-3">⭐</div>
          <p>清單為空，請先新增股票</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {data.stocks.map(stock => (
            <StockCard
              key={stock.stock_code}
              stock={stock}
              chartPoints={chartData?.[stock.stock_code]}
              chartLoading={chartLoading}
              onView={() => navigate(`/stocks/${stock.stock_code}`)}
              onRemove={() => remove.mutate(stock.stock_code)}
              removing={remove.isPending}
            />
          ))}
        </div>
      )}
    </div>
  )
}


// ── StockCard ─────────────────────────────────────────────────
interface CardProps {
  stock: WatchlistStock
  chartPoints?: ChartPoint[]
  chartLoading: boolean
  onView: () => void
  onRemove: () => void
  removing: boolean
}

function StockCard({ stock, chartPoints, chartLoading, onView, onRemove, removing }: CardProps) {
  const up   = (stock.change_pct ?? 0) >= 0
  const flat = stock.change_pct === 0

  const changeCls = flat
    ? 'text-slate-500'
    : up
      ? 'text-red-600'
      : 'text-green-600'

  const changeArrow = flat ? '' : up ? '▲' : '▼'

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm hover:shadow-md transition-shadow flex flex-col">

      {/* Card Header */}
      <div className="px-4 pt-4 pb-2">
        <div className="flex items-start justify-between gap-2">
          <button onClick={onView} className="text-left group min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="font-bold text-blue-700 group-hover:text-blue-900 transition text-base leading-tight">
                {stock.stock_code}
              </span>
              <span className="text-slate-600 text-sm truncate max-w-[120px]">
                {stock.stock_name}
              </span>
            </div>
          </button>

          <div className="flex items-center gap-2 shrink-0">
            <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
              stock.market === 'TWSE'
                ? 'bg-blue-100 text-blue-700'
                : 'bg-emerald-100 text-emerald-700'
            }`}>
              {stock.market}
            </span>
            <button
              onClick={onRemove}
              disabled={removing}
              title="從清單移除"
              className="text-slate-300 hover:text-red-400 disabled:opacity-40 transition p-0.5 rounded"
            >
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
        </div>

        {/* 產業 */}
        <p className="text-xs text-slate-400 mt-0.5">{stock.industry}</p>
      </div>

      {/* MA Chart */}
      <div className="px-3">
        <MiniMAChart data={chartPoints ?? []} loading={chartLoading && !chartPoints} />
      </div>

      {/* Chart legend */}
      <div className="px-4 flex items-center gap-3 text-xs text-slate-400 mt-0.5">
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 h-0.5 bg-slate-300 rounded" />收盤
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 h-0.5 bg-blue-500 rounded" />MA5
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 h-0.5 bg-orange-400 rounded" />MA20
        </span>
      </div>

      {/* Price Footer */}
      <div className="px-4 pt-2 pb-4 mt-auto flex items-end justify-between">
        {stock.close != null ? (
          <>
            <div>
              <span className="text-xl font-bold text-slate-800 tabular-nums">
                {stock.close.toLocaleString()}
              </span>
              {stock.price_date && (
                <p className="text-xs text-slate-400 mt-0.5">{stock.price_date}</p>
              )}
            </div>
            <div className={`text-right ${changeCls}`}>
              <div className="text-base font-semibold tabular-nums">
                {changeArrow} {stock.change_pct != null
                  ? `${up && !flat ? '+' : ''}${stock.change_pct.toFixed(2)}%`
                  : '—'}
              </div>
              {stock.note && (
                <div className="text-xs text-slate-400 mt-0.5 max-w-[120px] truncate text-right">
                  {stock.note}
                </div>
              )}
            </div>
          </>
        ) : (
          <span className="text-slate-300 text-sm">尚無價格資料</span>
        )}
      </div>
    </div>
  )
}
