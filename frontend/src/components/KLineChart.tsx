import { useEffect, useRef } from 'react'
import {
  createChart, CandlestickSeries, LineSeries, HistogramSeries,
  type IChartApi, type ISeriesApi, ColorType, CrosshairMode,
} from 'lightweight-charts'
import type { PriceRow, IndicatorRow } from '../api/stocks'

interface Props {
  prices: PriceRow[]
  indicators: IndicatorRow[]
  subChart: 'macd' | 'rsi' | 'kd'
}

export default function KLineChart({ prices, indicators, subChart }: Props) {
  const mainRef = useRef<HTMLDivElement>(null)
  const subRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const subChartRef = useRef<IChartApi | null>(null)

  useEffect(() => {
    if (!mainRef.current || !subRef.current || !prices.length) return

    const commonOpts = {
      layout: { background: { type: ColorType.Solid, color: '#ffffff' }, textColor: '#64748b' },
      grid: { vertLines: { color: '#f1f5f9' }, horzLines: { color: '#f1f5f9' } },
      crosshair: { mode: CrosshairMode.Normal },
      timeScale: { borderColor: '#e2e8f0', timeVisible: true, secondsVisible: false },
      rightPriceScale: { borderColor: '#e2e8f0' },
    }

    // Main chart
    const main = createChart(mainRef.current, { ...commonOpts, height: 320 })
    chartRef.current = main

    const candleSeries: ISeriesApi<'Candlestick'> = main.addSeries(CandlestickSeries, {
      upColor: '#ef4444', downColor: '#22c55e',
      borderUpColor: '#ef4444', borderDownColor: '#22c55e',
      wickUpColor: '#ef4444', wickDownColor: '#22c55e',
    })
    candleSeries.setData(prices.map(p => ({
      time: p.date as any,
      open: p.open, high: p.high, low: p.low, close: p.close,
    })).reverse())

    const ma5 = main.addSeries(LineSeries, { color: '#f97316', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
    const ma20 = main.addSeries(LineSeries, { color: '#3b82f6', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
    const ma60 = main.addSeries(LineSeries, { color: '#ef4444', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })

    const indAsc = [...indicators].reverse()
    ma5.setData(indAsc.filter(i => i.ma5 != null).map(i => ({ time: i.date as any, value: i.ma5 })))
    ma20.setData(indAsc.filter(i => i.ma20 != null).map(i => ({ time: i.date as any, value: i.ma20 })))
    ma60.setData(indAsc.filter(i => i.ma60 != null).map(i => ({ time: i.date as any, value: i.ma60 })))

    main.timeScale().fitContent()

    // Sub chart
    const sub = createChart(subRef.current, { ...commonOpts, height: 120 })
    subChartRef.current = sub

    if (subChart === 'macd') {
      const macdLine = sub.addSeries(LineSeries, { color: '#3b82f6', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
      const signalLine = sub.addSeries(LineSeries, { color: '#f97316', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
      const hist = sub.addSeries(HistogramSeries, { priceLineVisible: false, lastValueVisible: false })

      macdLine.setData(indAsc.filter(i => i.macd != null).map(i => ({ time: i.date as any, value: i.macd })))
      signalLine.setData(indAsc.filter(i => i.macd_signal != null).map(i => ({ time: i.date as any, value: i.macd_signal })))
      hist.setData(indAsc.filter(i => i.macd_hist != null).map(i => ({
        time: i.date as any, value: i.macd_hist,
        color: i.macd_hist >= 0 ? '#ef444480' : '#22c55e80',
      })))
    } else if (subChart === 'rsi') {
      const rsi = sub.addSeries(LineSeries, { color: '#8b5cf6', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
      rsi.setData(indAsc.filter(i => i.rsi14 != null).map(i => ({ time: i.date as any, value: i.rsi14 })))
    } else {
      const k = sub.addSeries(LineSeries, { color: '#3b82f6', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
      const d = sub.addSeries(LineSeries, { color: '#f97316', lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
      k.setData(indAsc.filter(i => i.k_value != null).map(i => ({ time: i.date as any, value: i.k_value })))
      d.setData(indAsc.filter(i => i.d_value != null).map(i => ({ time: i.date as any, value: i.d_value })))
    }

    sub.timeScale().fitContent()

    // Sync time scales
    main.timeScale().subscribeVisibleLogicalRangeChange(range => {
      if (range) sub.timeScale().setVisibleLogicalRange(range)
    })
    sub.timeScale().subscribeVisibleLogicalRangeChange(range => {
      if (range) main.timeScale().setVisibleLogicalRange(range)
    })

    return () => { main.remove(); sub.remove() }
  }, [prices, indicators, subChart])

  return (
    <div>
      <div ref={mainRef} />
      <div ref={subRef} />
    </div>
  )
}
