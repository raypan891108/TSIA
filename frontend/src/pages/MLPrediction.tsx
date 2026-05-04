import { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { mlApi, StockPrediction, TopPicksResponse, V6Features, V7Features } from '../api/ml'

const SIGNAL_STYLES: Record<string, string> = {
  '強烈看漲': 'bg-red-100 text-red-700 border-red-200',
  '看漲':     'bg-orange-100 text-orange-700 border-orange-200',
  '中性':     'bg-slate-100 text-slate-600 border-slate-200',
  '偏弱':     'bg-blue-100 text-blue-600 border-blue-200',
  '看跌':     'bg-indigo-100 text-indigo-700 border-indigo-200',
}

// 靜態說明資料：用於 intro cards 的補充文字；版本清單本身由 API 動態決定。
// 新增模型後只需在此加一筆，不影響版本選單邏輯。
const MODEL_META: Record<number, {
  name:  string
  desc:  string
  tags:  string[]
  color: string
  badge: string
}> = {
  1: {
    name:  'Baseline',
    desc:  '基礎技術指標，單一 LightGBM 模型。',
    tags:  ['MA5/20', 'RSI', 'KD', 'MACD'],
    color: 'border-slate-300 bg-slate-50',
    badge: 'bg-slate-200 text-slate-600',
  },
  2: {
    name:  'Enhanced',
    desc:  '加入時序 Lag、籌碼累積、類股動能，LGB+XGB 混合。',
    tags:  ['Lag 特徵', '外資累積', '類股動能', 'LGB+XGB'],
    color: 'border-blue-200 bg-blue-50',
    badge: 'bg-blue-100 text-blue-700',
  },
  3: {
    name:  'Advanced',
    desc:  '新增價格型態與相對強弱，三模型融合 + Platt Scaling 機率校正。',
    tags:  ['價格型態', '相對強弱', 'LGB+XGB+CAT', 'Platt Scaling'],
    color: 'border-violet-200 bg-violet-50',
    badge: 'bg-violet-100 text-violet-700',
  },
  4: {
    name:  'Full Stack',
    desc:  '整合月營收 YoY、外資期貨 OI、新聞情緒、籌碼集中度四種另類資料。',
    tags:  ['月營收 YoY', '期貨 OI', '新聞情緒', '籌碼集中度'],
    color: 'border-emerald-200 bg-emerald-50',
    badge: 'bg-emerald-100 text-emerald-700',
  },
  5: {
    name:  'Precision',
    desc:  '動態混合權重（AUC 加權）、PR AUC 評估、回測模擬、特徵漂移偵測。',
    tags:  ['動態混合權重', 'PR AUC', '回測模擬', '漂移偵測'],
    color: 'border-amber-200 bg-amber-50',
    badge: 'bg-amber-100 text-amber-700',
  },
  6: {
    name:  'Momentum+',
    desc:  '新增 52 週高低位置與外資/投信連續買超天數，強化趨勢動能捕捉。',
    tags:  ['52週高低位置', '連續買超天數', '63 個特徵'],
    color: 'border-rose-200 bg-rose-50',
    badge: 'bg-rose-100 text-rose-700',
  },
  7: {
    name:  'NLP+',
    desc:  '在 v6 基礎上整合 FinBERT 中文金融情緒分析，納入新聞情緒動能作為第 69 個特徵。',
    tags:  ['FinBERT 情緒', '新聞量', '情緒趨勢', '69 個特徵'],
    color: 'border-violet-200 bg-violet-50',
    badge: 'bg-violet-100 text-violet-700',
  },
}

function ScoreBar({ score }: { score: number }) {
  const pct = Math.min(100, Math.max(0, score))
  const color =
    pct >= 65 ? 'bg-red-500'    :
    pct >= 55 ? 'bg-orange-400' :
    pct >= 50 ? 'bg-yellow-400' :
    'bg-slate-300'
  return (
    <div className="flex items-center gap-2">
      <div className="w-24 bg-slate-100 rounded-full h-1.5 overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-sm font-medium tabular-nums w-10 text-right">{pct.toFixed(1)}</span>
    </div>
  )
}

function V6Badge({ f }: { f: V6Features }) {
  return (
    <div className="flex flex-wrap gap-2 text-xs text-slate-500 mt-1">
      <span title="收盤在 52 週高低區間的位置（0=低點 1=高點）">
        52週位置 <strong className="text-slate-700">{(f.pos_52w * 100).toFixed(0)}%</strong>
      </span>
      <span className="text-slate-300">·</span>
      <span title="收盤 / 52 週最高價">
        距高點 <strong className="text-slate-700">{(f.high_52w_ratio * 100).toFixed(1)}%</strong>
      </span>
      <span className="text-slate-300">·</span>
      <span title="外資連續買超天數">
        外資連買 <strong className="text-slate-700">{f.foreign_net_streak}天</strong>
      </span>
      <span className="text-slate-300">·</span>
      <span title="投信連續買超天數">
        投信連買 <strong className="text-slate-700">{f.trust_net_streak}天</strong>
      </span>
    </div>
  )
}

function V7Badge({ f }: { f: V7Features }) {
  const scoreColor =
    f.finbert_score >= 0.3  ? 'text-green-600' :
    f.finbert_score <= -0.3 ? 'text-red-500'   : 'text-slate-600'
  const trendIcon =
    f.finbert_trend > 0.05  ? '↑' :
    f.finbert_trend < -0.05 ? '↓' : '→'
  return (
    <div className="flex flex-wrap gap-2 text-xs text-slate-500 mt-1">
      {f.has_finbert_data ? (
        <>
          <span title="FinBERT 7日情緒均分（-1負面 ~ +1正面）">
            情緒 <strong className={scoreColor}>{f.finbert_score >= 0 ? '+' : ''}{f.finbert_score.toFixed(2)}</strong>
          </span>
          <span className="text-slate-300">·</span>
          <span title="情緒趨勢（3日 vs 7日均分，正值代表短線升溫）">
            趨勢 <strong className="text-slate-700">{trendIcon}</strong>
          </span>
          <span className="text-slate-300">·</span>
          <span title="過去 3 日新聞篇數">
            新聞 <strong className="text-slate-700">{f.news_vol_3d}篇</strong>
          </span>
        </>
      ) : (
        <span className="text-slate-400 italic">無 FinBERT 資料（情緒特徵填 0）</span>
      )}
    </div>
  )
}

export default function MLPrediction() {
  const navigate = useNavigate()

  // 0 = 未初始化（等待 API 回傳推薦版本）
  const [model,     setModel]    = useState(0)
  const [minScore,  setMinScore] = useState(70)
  const [limit,     setLimit]    = useState(100)
  const [introOpen, setIntroOpen] = useState(false)

  const [modelCache, setModelCache] = useState<Record<number, TopPicksResponse>>({})
  const [loadingFor, setLoadingFor] = useState<number | null>(null)
  const [error,      setError]      = useState<string | null>(null)
  const cacheParams    = useRef<Record<number, { minScore: number; limit: number }>>({})
  const initializedRef = useRef(false)
  const abortCtrlRef   = useRef<AbortController | null>(null)

  const { data: status } = useQuery({
    queryKey: ['ml-status'],
    queryFn:  () => mlApi.status(),
    staleTime: 60_000,
  })

  // API 載入後自動選推薦版本（只執行一次）
  useEffect(() => {
    if (!status || initializedRef.current) return
    initializedRef.current = true
    const target = status.recommended ?? status.latest_trained
    if (target) setModel(target)
  }, [status])

  const modelTrained = (v: number) =>
    status?.models.find(m => m.version === v)?.trained ?? false

  const runPick = async (targetModel: number, force: boolean) => {
    abortCtrlRef.current?.abort()
    const ctrl = new AbortController()
    abortCtrlRef.current = ctrl

    setLoadingFor(targetModel)
    setError(null)
    try {
      const data = await mlApi.topPicks(targetModel, limit, minScore, force, ctrl.signal)
      if (ctrl.signal.aborted) return
      setModelCache(prev => ({ ...prev, [targetModel]: data }))
      cacheParams.current[targetModel] = { minScore, limit }
      setLoadingFor(null)
    } catch (e) {
      if (ctrl.signal.aborted) return
      setError(String(e))
      setLoadingFor(null)
    }
  }

  useEffect(() => () => abortCtrlRef.current?.abort(), [])

  // 切換版本或 status 載入後，自動觸發掃描（首次或無快取）
  useEffect(() => {
    if (!status || model === 0) return
    if (!modelTrained(model)) return
    if (modelCache[model] !== undefined) return
    if (loadingFor !== null) return
    runPick(model, false)
  }, [model, status])   // eslint-disable-line react-hooks/exhaustive-deps

  const currentData = modelCache[model]
  const results: StockPrediction[] = currentData?.results ?? []
  const busy = loadingFor === model
  const cachedP = cacheParams.current[model]
  const settingsChanged = !!cachedP &&
    (cachedP.minScore !== minScore || cachedP.limit !== limit)

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">

      {/* Header */}
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-800">AI 智能選股</h1>
          <p className="text-slate-500 text-sm mt-1">
            機器學習模型預測 3 日漲幅超過 3% 機率，依分數由高到低排列
          </p>
        </div>
        <button
          onClick={() => setIntroOpen(o => !o)}
          className="flex items-center gap-1.5 px-3 py-1.5 text-sm text-slate-500 hover:text-slate-700 border border-slate-200 hover:border-slate-300 rounded-lg bg-white transition shrink-0"
        >
          <span>{introOpen ? '▲' : '▼'}</span>
          模型說明
        </button>
      </div>

      {/* Model intro cards（collapsible，版本清單由 API 動態提供） */}
      {introOpen && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {(status?.models ?? []).map(m => {
            const meta  = MODEL_META[m.version]
            const color = meta?.color ?? 'border-slate-200 bg-slate-50'
            const badge = meta?.badge ?? 'bg-slate-100 text-slate-600'
            const isRec = m.version === status?.recommended
            return (
              <div
                key={m.version}
                onClick={() => setModel(m.version)}
                className={`relative border-2 rounded-xl p-4 transition cursor-pointer hover:shadow-md
                  ${color}
                  ${!m.trained ? 'opacity-60' : ''}
                  ${model === m.version ? 'ring-2 ring-blue-500 ring-offset-1' : ''}
                `}
              >
                {isRec && m.trained && (
                  <span className="absolute -top-2.5 right-3 bg-emerald-500 text-white text-xs font-bold px-2 py-0.5 rounded-full">
                    推薦
                  </span>
                )}
                {!m.trained && (
                  <span className="absolute -top-2.5 right-3 bg-slate-400 text-white text-xs font-bold px-2 py-0.5 rounded-full">
                    未訓練
                  </span>
                )}
                <div className="flex items-center gap-2 mb-2">
                  <span className={`text-xs font-bold px-2 py-0.5 rounded-full ${badge}`}>
                    v{m.version}
                  </span>
                  <span className="font-semibold text-slate-700 text-sm">
                    {meta?.name ?? `Model v${m.version}`}
                  </span>
                </div>
                {meta?.desc && (
                  <p className="text-xs text-slate-500 leading-relaxed mb-3">{meta.desc}</p>
                )}
                {meta?.tags && (
                  <div className="flex flex-wrap gap-1 mb-3">
                    {meta.tags.map(tag => (
                      <span key={tag} className="text-xs bg-white/70 text-slate-600 px-1.5 py-0.5 rounded border border-slate-200">
                        {tag}
                      </span>
                    ))}
                  </div>
                )}
                {m.n_features != null && (
                  <div className="text-xs text-slate-400 font-mono">{m.n_features} 個特徵</div>
                )}
              </div>
            )
          })}
        </div>
      )}

      {/* 控制列 */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-end gap-4">

        {/* Model version — 下拉選單，選項由 API 動態決定 */}
        <div>
          <label className="text-xs font-medium text-slate-500 block mb-1.5">模型版本</label>
          <select
            value={model || ''}
            onChange={e => setModel(Number(e.target.value))}
            disabled={!status}
            className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm text-slate-700 bg-white
                       focus:outline-none focus:ring-2 focus:ring-blue-500
                       disabled:bg-slate-50 disabled:text-slate-400 min-w-[180px]"
          >
            {!status && <option value="">載入中...</option>}
            {(status?.models ?? []).map(m => (
              <option key={m.version} value={m.version}>
                {`v${m.version}`}
                {MODEL_META[m.version]?.name ? ` · ${MODEL_META[m.version].name}` : ''}
                {!m.trained ? ' (未訓練)' : ''}
                {m.version === status?.recommended ? ' ★' : ''}
              </option>
            ))}
          </select>
        </div>

        {/* Min score */}
        <div className="flex-1 min-w-[160px]">
          <label className="text-xs font-medium text-slate-500 block mb-1.5">
            最低分數門檻：<span className="text-blue-600 font-semibold">{minScore}</span>
          </label>
          <input
            type="range"
            min={40} max={70} step={5}
            value={minScore}
            onChange={e => setMinScore(Number(e.target.value))}
            className="w-full accent-blue-600"
          />
          <div className="flex justify-between text-xs text-slate-400 mt-0.5">
            <span>40</span><span>55</span><span>70</span>
          </div>
        </div>

        {/* Limit */}
        <div>
          <label className="text-xs font-medium text-slate-500 block mb-1.5">顯示筆數</label>
          <select
            value={limit}
            onChange={e => setLimit(Number(e.target.value))}
            className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm text-slate-700 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {[10, 20, 50, 100].map(n => (
              <option key={n} value={n}>前 {n} 筆</option>
            ))}
          </select>
        </div>

        {/* Refresh */}
        <button
          onClick={() => runPick(model, true)}
          disabled={busy || !modelTrained(model) || model === 0}
          className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white rounded-lg text-sm font-medium transition"
        >
          {busy
            ? <><span className="animate-spin inline-block w-4 h-4 border-2 border-white border-t-transparent rounded-full" />掃描中...</>
            : <><span>⟳</span>重新掃描</>
          }
        </button>
      </div>

      {/* Settings changed hint */}
      {settingsChanged && !busy && (
        <div className="flex items-center gap-2 text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
          <span>⚠</span>
          <span>門檻或筆數已變更，目前顯示舊設定結果，點選「重新掃描」以套用新設定</span>
        </div>
      )}

      {/* Cache info */}
      {currentData && (
        <div className="flex items-center gap-2 text-xs text-slate-500">
          {currentData.cached
            ? <><span className="w-2 h-2 rounded-full bg-amber-400 inline-block" />使用快取資料</>
            : <><span className="w-2 h-2 rounded-full bg-green-500 inline-block" />掃描完成</>
          }
          <span className="text-slate-400">· 共 {currentData.total} 筆符合條件</span>
          <span className="text-slate-400">· 模型 v{currentData.model}</span>
          {cachedP && (
            <span className="text-slate-400">· 門檻 {cachedP.minScore} · 前 {cachedP.limit} 筆</span>
          )}
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-red-700 text-sm">
          {error}
        </div>
      )}

      {/* Loading skeleton */}
      {busy && !currentData && (
        <div className="space-y-2">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="bg-white border border-slate-100 rounded-xl h-14 animate-pulse" />
          ))}
        </div>
      )}

      {/* Results table */}
      {results.length > 0 && (
        <div className={`bg-white border border-slate-200 rounded-xl overflow-hidden ${busy ? 'opacity-60' : ''}`}>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-100 bg-slate-50">
                <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 w-10">#</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500">代號</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 hidden sm:table-cell">日期</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500">分數</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 hidden md:table-cell">機率</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500">訊號</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-50">
              {results.map((r, i) => (
                <tr
                  key={r.stock_code}
                  onClick={() => navigate(`/stocks/${r.stock_code}`)}
                  className="hover:bg-slate-50 cursor-pointer transition"
                >
                  <td className="px-4 py-3 text-slate-400 font-mono text-xs">{i + 1}</td>
                  <td className="px-4 py-3">
                    <span className="font-semibold text-slate-800">{r.stock_code}</span>
                    {r.v6_features && <V6Badge f={r.v6_features} />}
                    {r.v7_features && <V7Badge f={r.v7_features} />}
                  </td>
                  <td className="px-4 py-3 text-slate-500 hidden sm:table-cell font-mono text-xs">{r.date}</td>
                  <td className="px-4 py-3"><ScoreBar score={r.score} /></td>
                  <td className="px-4 py-3 text-slate-600 font-mono hidden md:table-cell">
                    {(r.probability * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3">
                    <span className={`px-2 py-0.5 rounded-full text-xs font-medium border ${SIGNAL_STYLES[r.signal] ?? 'bg-slate-100 text-slate-600 border-slate-200'}`}>
                      {r.signal}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Empty state */}
      {!busy && !error && currentData && results.length === 0 && (
        <div className="text-center py-16 text-slate-400">
          <div className="text-4xl mb-3">🔍</div>
          <p>沒有符合條件的股票</p>
          <p className="text-sm mt-1">試試降低分數門檻</p>
        </div>
      )}

      {/* Not trained state */}
      {!busy && model !== 0 && !modelTrained(model) && (
        <div className="text-center py-16 text-slate-400">
          <div className="text-4xl mb-3">🤖</div>
          <p className="font-medium text-slate-600">模型 v{model} 尚未訓練</p>
          <p className="mt-2 font-mono text-sm bg-slate-100 inline-block px-3 py-1 rounded">
            {model === 1 ? 'python -m ml.train' : `python -m ml.train_v${model}`}
          </p>
        </div>
      )}

    </div>
  )
}
