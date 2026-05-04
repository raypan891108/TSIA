import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { client } from '../api/client'
import { getCrawlerStatus, triggerDaily, triggerBackfill, updateStocks } from '../api/crawler'

export default function Status() {
  const qc = useQueryClient()
  const [backfillStart, setBackfillStart] = useState('')
  const [backfillEnd, setBackfillEnd] = useState('')
  const [msg, setMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)

  const { data: health } = useQuery({
    queryKey: ['health'],
    queryFn: () => client.get('/health').then(r => r.data),
    refetchInterval: 15_000,
  })

  const { data: status, refetch } = useQuery({
    queryKey: ['crawler-status'],
    queryFn: getCrawlerStatus,
    refetchInterval: 10_000,
  })

  const flash = (type: 'ok' | 'err', text: string) => {
    setMsg({ type, text })
    setTimeout(() => setMsg(null), 4000)
  }

  const daily = useMutation({
    mutationFn: () => triggerDaily(),
    onSuccess: (d) => { flash('ok', d.message); qc.invalidateQueries({ queryKey: ['crawler-status'] }) },
    onError: (e: any) => flash('err', e.response?.data?.detail ?? '執行失敗'),
  })

  const backfill = useMutation({
    mutationFn: () => triggerBackfill(backfillStart, backfillEnd || undefined),
    onSuccess: (d) => { flash('ok', d.message); qc.invalidateQueries({ queryKey: ['crawler-status'] }) },
    onError: (e: any) => flash('err', e.response?.data?.detail ?? '執行失敗'),
  })

  const syncStocks = useMutation({
    mutationFn: updateStocks,
    onSuccess: (d) => flash('ok', `${d.message}（${JSON.stringify(d.counts)}）`),
    onError: (e: any) => flash('err', e.response?.data?.detail ?? '執行失敗'),
  })

  return (
    <div className="p-8 max-w-3xl">
      <h1 className="text-2xl font-bold text-slate-800 mb-6">系統狀態</h1>

      {msg && (
        <div className={`mb-6 px-4 py-3 rounded-lg text-sm ${
          msg.type === 'ok' ? 'bg-green-50 text-green-700 border border-green-200'
                            : 'bg-red-50 text-red-700 border border-red-200'
        }`}>{msg.text}</div>
      )}

      {/* DB 健康狀態 */}
      <Section title="資料庫">
        <Row label="連線狀態" value={health?.database === 'ok' ? '✅ 正常' : `❌ ${health?.database ?? '—'}`} />
      </Section>

      {/* 爬蟲狀態 */}
      <Section title="爬蟲狀態">
        <Row label="執行中" value={status?.running ? '⚡ 執行中' : '✅ 閒置'} />
        <Row label="最後執行" value={status?.last_run ? new Date(status.last_run).toLocaleString('zh-TW') : '—'} />
        <Row label="最後更新日期" value={status?.last_date ?? '—'} />
        {status?.errors && status.errors.length > 0 && (
          <div className="mt-3 bg-red-50 border border-red-200 rounded-lg p-3 text-sm text-red-700">
            <div className="font-medium mb-1">錯誤訊息</div>
            {status.errors.map((e, i) => <div key={i}>{e}</div>)}
          </div>
        )}
        {status?.results && Object.keys(status.results).length > 0 && (
          <div className="mt-3 grid grid-cols-2 gap-2">
            {Object.entries(status.results).map(([k, v]) => (
              <div key={k} className="bg-slate-50 rounded-lg px-3 py-2 text-sm">
                <span className="text-slate-500">{k}：</span>
                <span className="font-medium text-slate-800">{String(v)}</span>
              </div>
            ))}
          </div>
        )}
        <button
          onClick={() => refetch()}
          className="mt-3 text-xs text-blue-600 hover:text-blue-800"
        >
          重新整理
        </button>
      </Section>

      {/* 操作 */}
      <Section title="手動觸發">
        <div className="space-y-4">
          {/* 每日更新 */}
          <div className="flex items-center gap-3">
            <button
              onClick={() => daily.mutate()}
              disabled={daily.isPending || status?.running}
              className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-medium rounded-lg transition"
            >
              {daily.isPending ? '執行中…' : '執行今日更新'}
            </button>
            <span className="text-slate-500 text-sm">爬蟲 + 指標計算 + Price Labels（背景執行）</span>
          </div>

          {/* 補抓歷史 */}
          <div>
            <div className="text-sm font-medium text-slate-700 mb-2">補抓歷史資料</div>
            <div className="flex items-center gap-2 flex-wrap">
              <input
                type="date"
                value={backfillStart}
                onChange={e => setBackfillStart(e.target.value)}
                className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                placeholder="開始日期"
              />
              <span className="text-slate-400">～</span>
              <input
                type="date"
                value={backfillEnd}
                onChange={e => setBackfillEnd(e.target.value)}
                className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                placeholder="結束日期（選填）"
              />
              <button
                onClick={() => backfill.mutate()}
                disabled={!backfillStart || backfill.isPending || status?.running}
                className="px-4 py-1.5 bg-purple-600 hover:bg-purple-700 disabled:bg-purple-300 text-white text-sm font-medium rounded-lg transition"
              >
                {backfill.isPending ? '執行中…' : '開始補抓'}
              </button>
            </div>
          </div>

          {/* 更新股票清單 */}
          <div className="flex items-center gap-3">
            <button
              onClick={() => syncStocks.mutate()}
              disabled={syncStocks.isPending}
              className="px-4 py-2 bg-slate-700 hover:bg-slate-800 disabled:bg-slate-400 text-white text-sm font-medium rounded-lg transition"
            >
              {syncStocks.isPending ? '更新中…' : '更新股票清單'}
            </button>
            <span className="text-slate-500 text-sm">從證交所 / 櫃買中心重新抓取股票清單</span>
          </div>
        </div>
      </Section>
    </div>
  )
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="bg-white rounded-xl border border-slate-200 p-5 mb-4">
      <h2 className="font-semibold text-slate-700 mb-4">{title}</h2>
      {children}
    </div>
  )
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between py-1.5 text-sm border-b border-slate-100 last:border-0">
      <span className="text-slate-500">{label}</span>
      <span className="font-medium text-slate-800">{value}</span>
    </div>
  )
}
