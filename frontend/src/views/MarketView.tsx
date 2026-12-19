import React, { useEffect, useMemo, useState } from 'react'
import type * as echarts from 'echarts'
import { Search, ShoppingCart } from 'lucide-react'
import { apiGet, apiPost, fmtNum, fmtPct, getChartPalette, pnlColor, pnlHex } from '../api'
import { EChartBox } from '../components/EChartBox'

interface Props {
  initialCode?: string | null
  cnColor: boolean
  dark?: boolean
  onPaperUpdated: () => void
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}

export const MarketView: React.FC<Props> = ({ initialCode, cnColor, dark = false, onPaperUpdated, onToast }) => {
  const [query, setQuery] = useState('')
  const [industry, setIndustry] = useState('ALL')
  const [industries, setIndustries] = useState<string[]>([])
  const [stocks, setStocks] = useState<any[]>([])
  const [selectedCode, setSelectedCode] = useState<string>(initialCode || '600519')
  const [detail, setDetail] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [orderShares, setOrderShares] = useState(100)

  const cp = getChartPalette(dark)

  useEffect(() => {
    if (initialCode) setSelectedCode(initialCode)
  }, [initialCode])

  useEffect(() => {
    const t = window.setTimeout(async () => {
      try {
        const res = await apiGet(`/api/market/stocks?q=${encodeURIComponent(query)}&industry=${encodeURIComponent(industry)}&limit=120`)
        setStocks(res.stocks || [])
        if (res.industries?.length) setIndustries(res.industries)
        if (!selectedCode && res.stocks?.[0]) setSelectedCode(res.stocks[0].code)
      } catch {
        // ignore
      }
    }, 150)
    return () => window.clearTimeout(t)
  }, [query, industry])

  useEffect(() => {
    if (!selectedCode) return
    setLoading(true)
    apiGet(`/api/market/stock/${selectedCode}?bars=260`)
      .then((res) => setDetail(res))
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [selectedCode])

  const quickTrade = async (side: 'BUY' | 'SELL') => {
    if (!detail) return
    try {
      const res = await apiPost('/api/paper/order', {
        code: detail.code,
        side,
        shares: orderShares,
        reason: `K线终端快捷${side === 'BUY' ? '买入' : '卖出'}`,
      })
      onToast(`${side} ${detail.code} ${res.order.shares}股 @ ¥${res.order.price} 成交`, 'ok')
      onPaperUpdated()
    } catch (e: any) {
      onToast(`模拟委托失败: ${e.message}`, 'err')
    }
  }

  const klineOption: echarts.EChartsOption = useMemo(() => {
    if (!detail?.kline) return {}
    const up = pnlHex(1, cnColor)
    const dn = pnlHex(-1, cnColor)
    const { dates, ohlc, volume, ma5, ma20, ma60 } = detail.kline
    const volColors = ohlc.map((r: number[]) => (r[1] >= r[0] ? up : dn))
    return {
      backgroundColor: 'transparent',
      animation: false,
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross', lineStyle: { color: cp.axisLabel } },
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11.5 },
      },
      axisPointer: { link: [{ xAxisIndex: 'all' }] },
      legend: { top: 0, left: 6, itemWidth: 10, itemHeight: 6, textStyle: { color: cp.legendText, fontSize: 11 } },
      grid: [
        { left: 52, right: 16, top: 30, height: '58%' },
        { left: 52, right: 16, top: '74%', height: '16%' },
      ],
      xAxis: [
        { type: 'category', data: dates, axisLabel: { show: false }, axisLine: { lineStyle: { color: cp.axisLine } } },
        { type: 'category', gridIndex: 1, data: dates, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      ],
      yAxis: [
        { scale: true, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
        { scale: true, gridIndex: 1, splitNumber: 2, axisLabel: { show: false }, splitLine: { show: false } },
      ],
      dataZoom: [
        { type: 'inside', xAxisIndex: [0, 1], start: 45, end: 100 },
        { type: 'slider', xAxisIndex: [0, 1], bottom: 0, height: 16, borderColor: cp.axisLine, backgroundColor: cp.heatMid, fillerColor: cp.primaryAreaTop, textStyle: { color: cp.axisLabel, fontSize: 9.5 }, start: 45, end: 100 },
      ],
      series: [
        {
          name: 'K线',
          type: 'candlestick',
          data: ohlc,
          itemStyle: { color: up, color0: dn, borderColor: up, borderColor0: dn },
        },
        { name: 'MA5', type: 'line', data: ma5, showSymbol: false, itemStyle: { color: cp.primary }, lineStyle: { color: cp.primary, width: 1.2 } },
        { name: 'MA20', type: 'line', data: ma20, showSymbol: false, itemStyle: { color: cp.alpha }, lineStyle: { color: cp.alpha, width: 1.2 } },
        { name: 'MA60', type: 'line', data: ma60, showSymbol: false, itemStyle: { color: cp.benchmark }, lineStyle: { color: cp.benchmark, width: 1.2, type: 'dashed' } },
        {
          name: '成交量',
          type: 'bar',
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: volume.map((v: number, i: number) => ({ value: v, itemStyle: { color: volColors[i], opacity: 0.72 } })),
        },
      ],
    }
  }, [detail, cnColor, cp])

  const finOption: echarts.EChartsOption = useMemo(() => {
    const fins = detail?.financials || []
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      legend: { top: 0, left: 6, itemWidth: 10, itemHeight: 6, textStyle: { color: cp.legendText, fontSize: 10.5 } },
      grid: { left: 42, right: 42, top: 34, bottom: 24 },
      xAxis: { type: 'category', data: fins.map((x: any) => x.period), axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: [
        { type: 'value', name: '同比%', nameTextStyle: { color: cp.axisLabel, fontSize: 10 }, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
        { type: 'value', name: 'ROE%', nameTextStyle: { color: cp.axisLabel, fontSize: 10 }, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { show: false } },
      ],
      series: [
        { name: '营收同比%', type: 'bar', barMaxWidth: 14, data: fins.map((x: any) => x.rev_yoy), itemStyle: { color: cp.primary, borderRadius: [2, 2, 0, 0] } },
        { name: '净利同比%', type: 'bar', barMaxWidth: 14, data: fins.map((x: any) => x.profit_yoy), itemStyle: { color: cp.alpha, borderRadius: [2, 2, 0, 0] } },
        { name: 'ROE%', type: 'line', yAxisIndex: 1, data: fins.map((x: any) => x.roe), itemStyle: { color: cp.drawdown }, lineStyle: { color: cp.drawdown, width: 1.8 } },
      ],
    }
  }, [detail, cp])

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-3.5">
      {/* Left 4 Cols: Stock Watchlist */}
      <div className="panel xl:col-span-4 flex flex-col max-h-[calc(100dvh-110px)]">
        <div className="panel-header">
          <span>股票池行情 ({stocks.length})</span>
          <select
            value={industry}
            onChange={(e) => setIndustry(e.target.value)}
            className="input-field py-0.5 px-2 text-[11px] max-w-[130px]"
          >
            <option value="ALL">全部行业</option>
            {industries.map((ind) => (
              <option key={ind} value={ind}>{ind}</option>
            ))}
          </select>
        </div>
        <div className="p-2.5 border-b border-line">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-muted absolute left-2.5 top-2" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="输入代码 / 简称 / 行业..."
              className="input-field pl-8 py-1 text-xs"
            />
          </div>
        </div>
        <div className="flex-1 overflow-y-auto">
          <table className="data-table">
            <thead className="sticky top-0 z-10">
              <tr>
                <th>代码/简称</th>
                <th className="text-right">现价</th>
                <th className="text-right">涨跌幅</th>
                <th className="text-right">ROE%</th>
                <th className="text-right">净利增速</th>
              </tr>
            </thead>
            <tbody>
              {stocks.map((s) => (
                <tr
                  key={s.code}
                  onClick={() => setSelectedCode(s.code)}
                  className={`cursor-pointer ${selectedCode === s.code ? 'bg-[var(--accent-soft)]' : ''}`}
                >
                  <td>
                    <span className="font-mono text-accent font-medium mr-1.5">{s.code}</span>
                    <span className="text-ink">{s.name}</span>
                  </td>
                  <td className="text-right font-mono tabular-nums">{fmtNum(s.close, 2)}</td>
                  <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(s.ret1, cnColor)}`}>
                    {fmtPct(s.ret1, 2, true)}
                  </td>
                  <td className="text-right font-mono tabular-nums text-sub">{s.roe_pit !== null ? fmtNum(s.roe_pit, 1) : '—'}</td>
                  <td className={`text-right font-mono tabular-nums ${pnlColor(s.profit_yoy, cnColor)}`}>
                    {s.profit_yoy !== null ? `${s.profit_yoy > 0 ? '+' : ''}${s.profit_yoy.toFixed(0)}%` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Right 8 Cols: Interactive K-Line + PIT Financial Statements */}
      <div className="xl:col-span-8 space-y-3.5">
        {detail ? (
          <>
            <div className="panel px-4 py-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-4 flex-wrap">
                <div className="flex items-baseline gap-2.5">
                  <span className="text-[17px] font-semibold text-ink tracking-[-0.02em]">{detail.name}</span>
                  <span className="font-mono text-[12.5px] text-accent font-medium">{detail.code}</span>
                  <span className="text-[12px] text-sub">{detail.industry}</span>
                </div>
                <div className={`text-[18px] font-semibold font-mono tabular-nums ${pnlColor(detail.latest?.ret1, cnColor)}`}>
                  ¥{fmtNum(detail.latest?.close, 2)}
                  <span className="text-[12.5px] ml-1.5">{fmtPct(detail.latest?.ret1, 2, true)}</span>
                </div>
                <div className="flex items-center gap-3.5 text-[11.5px] font-mono text-sub">
                  <span>PE {fmtNum(detail.latest?.pe_lag1, 1)}</span>
                  <span>PB {fmtNum(detail.latest?.pb_lag1, 2)}</span>
                  <span>ROE {fmtNum(detail.latest?.roe_pit, 1)}%</span>
                  <span>毛利率 {fmtNum(detail.latest?.gross_margin_pit, 1)}%</span>
                  <span>换手 {fmtPct(detail.latest?.turnover, 2)}</span>
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  step={100}
                  min={100}
                  value={orderShares}
                  onChange={(e) => setOrderShares(Number(e.target.value))}
                  className="input-field w-20 py-1 text-xs font-mono tabular-nums"
                  title="委托股数 (100股整数倍)"
                />
                <button onClick={() => quickTrade('BUY')} className="px-3 py-1.5 rounded-[4px] text-xs font-semibold whitespace-nowrap shrink-0 bg-[#D12F2F] text-white hover:bg-[#B82525] inline-flex items-center gap-1">
                  <ShoppingCart className="w-3.5 h-3.5" /> 模拟买
                </button>
                <button onClick={() => quickTrade('SELL')} className="px-3 py-1.5 rounded-[4px] text-xs font-semibold whitespace-nowrap shrink-0 bg-[#0E8A5D] text-white hover:bg-[#0B734D]">
                  模拟卖
                </button>
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <span>日线前复权 K 线 · MA5 / MA20 / MA60 · 成交量 (支持滚轮缩放)</span>
                <span className="font-mono text-[11px] text-muted">截止 {detail.latest?.date}</span>
              </div>
              <div className="panel-body">
                {loading ? (
                  <div className="skeleton h-[360px] w-full" />
                ) : (
                  <EChartBox option={klineOption} height={360} />
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
              <div className="panel">
                <div className="panel-header"><span>季度财报成长与盈利趋势 (PIT 公告日对齐)</span></div>
                <div className="panel-body">
                  {detail.financials?.length ? (
                    <EChartBox option={finOption} height={215} />
                  ) : (
                    <div className="h-[215px] flex items-center justify-center text-xs text-muted">该标的暂无缓存财报</div>
                  )}
                </div>
              </div>

              <div className="panel">
                <div className="panel-header"><span>历季核心财务指标明细</span></div>
                <div className="overflow-x-auto max-h-[240px] overflow-y-auto">
                  <table className="data-table">
                    <thead className="sticky top-0">
                      <tr>
                        <th>报告期</th>
                        <th>公告日</th>
                        <th className="text-right">ROE%</th>
                        <th className="text-right">毛利%</th>
                        <th className="text-right">营收YoY</th>
                        <th className="text-right">净利YoY</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[...(detail.financials || [])].reverse().map((r: any, idx: number) => (
                        <tr key={idx}>
                          <td className="font-mono font-medium">{r.period.slice(2)}</td>
                          <td className="font-mono text-sub">{r.announce_date.slice(2)}</td>
                          <td className="text-right font-mono tabular-nums">{fmtNum(r.roe, 1)}</td>
                          <td className="text-right font-mono tabular-nums">{fmtNum(r.gross_margin, 1)}</td>
                          <td className={`text-right font-mono tabular-nums ${pnlColor(r.rev_yoy, cnColor)}`}>{fmtNum(r.rev_yoy, 0, true)}%</td>
                          <td className={`text-right font-mono tabular-nums ${pnlColor(r.profit_yoy, cnColor)}`}>{fmtNum(r.profit_yoy, 0, true)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="panel p-12 text-center text-xs text-muted">请从左侧行情列表中选择一只股票</div>
        )}
      </div>
    </div>
  )
}
