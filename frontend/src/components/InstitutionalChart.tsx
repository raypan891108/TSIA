import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, ResponsiveContainer } from 'recharts'
import type { InstitutionalRow } from '../api/stocks'

interface Props {
  data: InstitutionalRow[]
}

export default function InstitutionalChart({ data }: Props) {
  const chartData = [...data].reverse().slice(-20).map(r => ({
    date: r.date.slice(5),
    外資: r.foreign_net,
    投信: r.trust_net,
    自營: r.dealer_net,
  }))

  return (
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={chartData} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
        <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#94a3b8' }} />
        <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} />
        <Tooltip
          contentStyle={{ fontSize: 12, borderRadius: 8 }}
          formatter={(v) => [`${Number(v).toLocaleString()} 張`]}
        />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine y={0} stroke="#94a3b8" />
        <Bar dataKey="外資" fill="#3b82f6" radius={[2, 2, 0, 0]} />
        <Bar dataKey="投信" fill="#22c55e" radius={[2, 2, 0, 0]} />
        <Bar dataKey="自營" fill="#f97316" radius={[2, 2, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}
