import { useState } from 'react'
import { useParams, useNavigate, useSearchParams } from 'react-router-dom'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { getStock, getPrices, getIndicators, getInstitutional, getNews, type NewsRow } from '../api/stocks'
import { listWatchlist, addToWatchlist, removeFromWatchlist } from '../api/watchlist'
import KLineChart from '../components/KLineChart'
import InstitutionalChart from '../components/InstitutionalChart'
import GptReport from '../components/GptReport'

type SubChart = 'macd' | 'rsi' | 'kd'
type Tab = 'chart' | 'gpt'
type Range = '1M' | '3M' | '6M' | '1Y' | 'ALL'

const RANGE_LIMITS: Record<Range, number> = { '1M': 22, '3M': 66, '6M': 130, '1Y': 252, 'ALL': 1500 }

export default function StockDetail() {
  const { code = '' } = useParams<{ code: string }>()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()

  const tab = (searchParams.get('tab') as Tab) ?? 'chart'
  const setTab = (t: Tab) => setSearchParams({ tab: t })

  const [subChart, setSubChart] = useState<SubChart>('macd')
  const [range, setRange] = useState<Range>('3M')

  const { data: detail, isLoading: loadingDetail } = useQuery({
    queryKey: ['stock', code],
    queryFn: () => getStock(code),
    enabled: !!code,
  })

  const { data: pricesData } = useQuery({
    queryKey: ['prices', code, range],
    queryFn: () => getPrices(code, { limit: RANGE_LIMITS[range] }),
    enabled: !!code,
  })

  const { data: indData } = useQuery({
    queryKey: ['indicators', code, range],
    queryFn: () => getIndicators(code, RANGE_LIMITS[range]),
    enabled: !!code,
  })

  const { data: instData } = useQuery({
    queryKey: ['institutional', code],
    queryFn: () => getInstitutional(code, 20),
    enabled: !!code,
  })

  const { data: newsData, isLoading: loadingNews } = useQuery({
    queryKey: ['news', code],
    queryFn: () => getNews(code, 20),
    enabled: !!code,
  })

  const qc = useQueryClient()
  const { data: watchlistData } = useQuery({
    queryKey: ['watchlist'],
    queryFn: listWatchlist,
  })
  const isWatched = watchlistData?.stocks.some(s => s.stock_code === code) ?? false

  const [watchMsg, setWatchMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)
  const flashWatch = (type: 'ok' | 'err', text: string) => {
    setWatchMsg({ type, text })
    setTimeout(() => setWatchMsg(null), 3000)
  }

  const addWatch = useMutation({
    mutationFn: () => addToWatchlist(code),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['watchlist'] }); flashWatch('ok', '已加入監控清單') },
    onError: (e: any) => flashWatch('err', e.response?.data?.detail ?? '加入失敗'),
  })

  const removeWatch = useMutation({
    mutationFn: () => removeFromWatchlist(code),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['watchlist'] }); flashWatch('ok', '已移除監控清單') },
    onError: (e: any) => flashWatch('err', e.response?.data?.detail ?? '移除失敗'),
  })

  if (loadingDetail) {
    return <div className="flex justify-center items-center h-64"><div className="w-8 h-8 border-4 border-blue-600 border-t-transparent rounded-full animate-spin" /></div>
  }

  if (!detail) {
    return <div className="p-8 text-slate-500">找不到股票 {code}</div>
  }

  const { stock, latest_price: lp, latest_indicators: li, latest_institutional: linst } = detail
  const priceUp = (lp?.change ?? 0) >= 0

  return (
    <div className="p-6 max-w-5xl">
      {/* 返回按鈕 */}
      <button onClick={() => navigate('/stocks')} className="text-sm text-slate-500 hover:text-slate-800 mb-4 flex items-center gap-1">
        ← 股票清單
      </button>

      {/* 股票標題列 */}
      <div className="flex flex-wrap items-center gap-4 mb-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-slate-800">{stock.stock_code}</h1>
            <span className="text-xl text-slate-500">{stock.stock_name}</span>
            <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
              stock.market === 'TWSE' ? 'bg-blue-100 text-blue-700' : 'bg-green-100 text-green-700'
            }`}>{stock.market}</span>
          </div>
          <div className="text-sm text-slate-400 mt-0.5">{stock.industry}</div>
        </div>
        <div className="ml-auto flex items-start gap-4">
          {/* 監控清單按鈕 */}
          <button
            onClick={() => isWatched ? removeWatch.mutate() : addWatch.mutate()}
            disabled={addWatch.isPending || removeWatch.isPending}
            className={`flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium rounded-lg border transition disabled:opacity-50 ${
              isWatched
                ? 'border-yellow-400 bg-yellow-50 text-yellow-700 hover:bg-yellow-100'
                : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            <span>{isWatched ? '★' : '☆'}</span>
            <span>{isWatched ? '已加入監控' : '加入監控'}</span>
          </button>
          {lp && (
            <div className="text-right">
              <div className="text-3xl font-bold text-slate-800">{lp.close.toLocaleString()}</div>
              <div className={`text-sm font-medium ${priceUp ? 'text-red-600' : 'text-green-600'}`}>
                {priceUp ? '+' : ''}{lp.change} ({priceUp ? '+' : ''}{lp.change_pct?.toFixed(2)}%)
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                量 {lp.volume?.toLocaleString()} · {lp.date}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 監控清單操作回饋 */}
      {watchMsg && (
        <div className={`mb-4 px-4 py-2.5 rounded-lg text-sm ${
          watchMsg.type === 'ok'
            ? 'bg-green-50 text-green-700 border border-green-200'
            : 'bg-red-50 text-red-700 border border-red-200'
        }`}>{watchMsg.text}</div>
      )}

      {/* Tab 切換 */}
      <div className="flex gap-1 mb-6 border-b border-slate-200">
        {(['chart', 'gpt'] as Tab[]).map(t => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-4 py-2 text-sm font-medium -mb-px border-b-2 transition ${
              tab === t ? 'border-blue-600 text-blue-600' : 'border-transparent text-slate-500 hover:text-slate-700'
            }`}
          >
            {t === 'chart' ? '圖表' : 'GPT 分析'}
          </button>
        ))}
      </div>

      {tab === 'chart' ? (
        <>
          {/* K 線圖 */}
          <div className="bg-white rounded-xl border border-slate-200 p-4 mb-4">
            <div className="flex items-center justify-between mb-3">
              <div className="flex gap-4 text-xs">
                <span className="flex items-center gap-1"><span className="w-6 h-0.5 bg-orange-400 inline-block" />MA5</span>
                <span className="flex items-center gap-1"><span className="w-6 h-0.5 bg-blue-500 inline-block" />MA20</span>
                <span className="flex items-center gap-1"><span className="w-6 h-0.5 bg-red-500 inline-block" />MA60</span>
              </div>
              <div className="flex gap-1">
                {(['1M', '3M', '6M', '1Y', 'ALL'] as Range[]).map(r => (
                  <button
                    key={r}
                    onClick={() => setRange(r)}
                    className={`px-2 py-0.5 text-xs rounded transition ${
                      range === r ? 'bg-blue-600 text-white' : 'text-slate-500 hover:bg-slate-100'
                    }`}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>
            {pricesData?.prices.length && indData?.indicators.length ? (
              <KLineChart prices={pricesData.prices} indicators={indData.indicators} subChart={subChart} />
            ) : (
              <div className="flex justify-center items-center h-40 text-slate-400">載入中…</div>
            )}
            <div className="flex gap-2 mt-2 justify-end">
              {(['macd', 'rsi', 'kd'] as SubChart[]).map(s => (
                <button
                  key={s}
                  onClick={() => setSubChart(s)}
                  className={`px-3 py-1 text-xs rounded-full transition ${
                    subChart === s ? 'bg-slate-800 text-white' : 'bg-slate-100 text-slate-500 hover:bg-slate-200'
                  }`}
                >
                  {s.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          {/* 技術指標速覽 */}
          {li && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 mb-4">
              <h2 className="font-semibold text-slate-700 mb-4">技術指標速覽 <span className="text-slate-400 text-sm font-normal">({li.date})</span></h2>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 text-sm">
                <IndicatorItem label="RSI 14" value={li.rsi14?.toFixed(2)}
                  note={li.rsi14 > 70 ? '超買 ⚠️' : li.rsi14 < 30 ? '超賣 ⚡' : '中性'} />
                <IndicatorItem label="KD" value={`K=${li.k_value?.toFixed(1)} D=${li.d_value?.toFixed(1)}`}
                  note={li.k_value > li.d_value ? '多頭排列' : '空頭排列'} />
                <IndicatorItem label="MACD Hist" value={li.macd_hist?.toFixed(4)}
                  note={li.macd_hist > 0 ? '正值 ▲' : '負值 ▼'} />
                <IndicatorItem label="BB 位置" value={li.bb_position?.toFixed(4)}
                  note={li.bb_position > 0.8 ? '近上軌' : li.bb_position < 0.2 ? '近下軌' : '中段'} />
                <IndicatorItem label="量比" value={li.volume_ratio?.toFixed(2)}
                  note={li.volume_ratio > 1.5 ? '放量' : li.volume_ratio < 0.7 ? '量縮' : '正常'} />
                <IndicatorItem label="MA5 / MA20 / MA60"
                  value={`${li.ma5?.toFixed(0)} / ${li.ma20?.toFixed(0)} / ${li.ma60?.toFixed(0)}`} />
              </div>
            </div>
          )}

          {/* 三大法人 */}
          {instData?.institutional.length ? (
            <div className="bg-white rounded-xl border border-slate-200 p-5 mb-4">
              <h2 className="font-semibold text-slate-700 mb-4">三大法人（近 20 日，張）</h2>
              <InstitutionalChart data={instData.institutional} />
              {linst && (
                <div className="grid grid-cols-4 gap-3 mt-4 text-sm">
                  {[
                    { label: '外資', value: linst.foreign_net },
                    { label: '投信', value: linst.trust_net },
                    { label: '自營', value: linst.dealer_net },
                    { label: '合計', value: linst.total_net },
                  ].map(({ label, value }) => (
                    <div key={label} className="text-center">
                      <div className="text-slate-400 text-xs mb-1">{label}</div>
                      <div className={`font-semibold ${value >= 0 ? 'text-red-600' : 'text-green-600'}`}>
                        {value >= 0 ? '+' : ''}{value?.toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : null}
        </>
      ) : (
        <div className="bg-white rounded-xl border border-slate-200 p-6">
          <GptReport stockCode={code} />
        </div>
      )}

      {/* 新聞 — tab 之外，兩個 tab 都看得到 */}
      <NewsSection news={newsData?.news} loading={loadingNews} />
    </div>
  )
}

function NewsSection({ news, loading }: { news?: NewsRow[]; loading: boolean }) {
  return (
    <div className="bg-white rounded-xl border border-slate-200 p-5 mt-4">
      <h2 className="font-semibold text-slate-700 mb-4">
        新聞
        {news && news.length > 0 && (
          <span className="text-slate-400 text-sm font-normal ml-2">（近 {news.length} 則）</span>
        )}
      </h2>

      {loading ? (
        <div className="flex justify-center py-6">
          <div className="w-5 h-5 border-2 border-blue-600 border-t-transparent rounded-full animate-spin" />
        </div>
      ) : !news || news.length === 0 ? (
        <div className="text-slate-400 text-sm py-4 text-center">尚無新聞資料</div>
      ) : (
        <ul className="divide-y divide-slate-100">
          {news.map((n, idx) => (
            <li key={`${n.date}-${idx}`} className="py-3 first:pt-0 last:pb-0">
              {n.url ? (
                <a
                  href={n.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="block group"
                >
                  <div className="flex items-baseline gap-2 text-xs text-slate-400 mb-1">
                    <span>{n.date}</span>
                    {n.source && <span>· {n.source}</span>}
                  </div>
                  <p className="text-sm text-slate-700 group-hover:text-blue-600 transition leading-relaxed">
                    {n.title}
                  </p>
                </a>
              ) : (
                <>
                  <div className="flex items-baseline gap-2 text-xs text-slate-400 mb-1">
                    <span>{n.date}</span>
                    {n.source && <span>· {n.source}</span>}
                  </div>
                  <p className="text-sm text-slate-700 leading-relaxed">{n.title}</p>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function IndicatorItem({ label, value, note }: { label: string; value?: string | number; note?: string }) {
  return (
    <div className="bg-slate-50 rounded-lg px-4 py-3">
      <div className="text-xs text-slate-400 mb-1">{label}</div>
      <div className="font-semibold text-slate-800">{value ?? '—'}</div>
      {note && <div className="text-xs text-slate-500 mt-0.5">{note}</div>}
    </div>
  )
}
