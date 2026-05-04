import {
  ResponsiveContainer, LineChart, Line,
  Tooltip, YAxis,
} from 'recharts'
import type { ChartPoint } from '../api/watchlist'

interface Props {
  data: ChartPoint[]
  loading?: boolean
}

function CustomTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-white border border-slate-200 rounded-lg shadow-md px-2.5 py-1.5 text-xs">
      <p className="text-slate-400 mb-1">{label}</p>
      {payload.map((p: any) => (
        <p key={p.dataKey} style={{ color: p.color }} className="font-medium">
          {p.name}：{p.value?.toLocaleString()}
        </p>
      ))}
    </div>
  )
}

export default function MiniMAChart({ data, loading }: Props) {
  if (loading) {
    return (
      <div className="h-20 bg-slate-100 rounded animate-pulse" />
    )
  }

  if (!data || data.length === 0) {
    return (
      <div className="h-20 flex items-center justify-center text-slate-300 text-xs">
        暫無資料
      </div>
    )
  }

  const closes = data.map(d => d.close)
  const min = Math.min(...closes)
  const max = Math.max(...closes)
  const pad = (max - min) * 0.1 || 1

  return (
    <ResponsiveContainer width="100%" height={80}>
      <LineChart data={data} margin={{ top: 4, right: 2, left: 2, bottom: 4 }}>
        <YAxis domain={[min - pad, max + pad]} hide />
        <Tooltip
          content={<CustomTooltip />}
          cursor={{ stroke: '#e2e8f0', strokeWidth: 1 }}
        />
        {/* 收盤價（細灰） */}
        <Line
          type="monotone"
          dataKey="close"
          name="收盤"
          stroke="#cbd5e1"
          strokeWidth={1}
          dot={false}
          isAnimationActive={false}
        />
        {/* MA5（藍） */}
        <Line
          type="monotone"
          dataKey="ma5"
          name="MA5"
          stroke="#3b82f6"
          strokeWidth={1.5}
          dot={false}
          isAnimationActive={false}
        />
        {/* MA20（橘） */}
        <Line
          type="monotone"
          dataKey="ma20"
          name="MA20"
          stroke="#f97316"
          strokeWidth={1.5}
          dot={false}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}
