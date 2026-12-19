import React, { useMemo, useState } from 'react'
import type * as echarts from 'echarts'
import { ArrowUpRight, Cpu, PieChart, ShieldAlert, ShieldCheck, TrendingUp, Trophy } from 'lucide-react'
import { EChartBox } from '../components/EChartBox'
import { fmtMoney, fmtNum, fmtPct, getChartPalette, gradeBadgeClass, pnlColor, pnlHex } from '../api'

interface Props {
  overview: any
  cnColor: boolean
  dark?: boolean
  onNavigate: (tab: string) => void
  onInspectFactor: (factorId: string) => void
  onInspectStock: (code: string) => void
}

export const OverviewView: React.FC<Props> = ({
  overview,
  cnColor,
  dark = false,
  onNavigate,
  onInspectFactor,
  onInspectStock,
}) => {
  const [chartTab, setChartTab] = useState<'nav' | 'dd' | 'annual'>('nav')
  const [showBaseline, setShowBaseline] = useState(true)

  const cp = getChartPalette(dark)
  const bt = overview?.latest_backtest
  const baseline_backtest = overview?.baseline_backtest
  const paper = overview?.paper
  const indexCompare = overview?.index_compare

  const equityOption: echarts.EChartsOption = useMemo(() => {
    if (!bt) return {}
    const dates: string[] = bt.curves?.dates || []
    const series: any[] = [
      {
        name: 'Champion 净值 (T+1 Open)',
        type: 'line',
        showSymbol: false,
        smooth: 0.15,
        data: bt.curves?.nav || [],
        itemStyle: { color: cp.primary },
        lineStyle: { color: cp.primary, width: 2.4 },
        areaStyle: {
          color: {
            type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
            colorStops: [
              { offset: 0, color: cp.primaryAreaTop },
              { offset: 1, color: cp.primaryAreaBot },
            ],
          },
        },
      },
      {
        name: `宽基基准 (${bt.config?.benchmark || '000300'})`,
        type: 'line',
        showSymbol: false,
        data: bt.curves?.benchmark_nav || [],
        itemStyle: { color: cp.benchmark },
        lineStyle: { color: cp.benchmark, width: 1.4, type: 'dashed' },
      },
      {
        name: '超额净值 Alpha',
        type: 'line',
        showSymbol: false,
        data: bt.curves?.excess_nav || [],
        itemStyle: { color: cp.alpha },
        lineStyle: { color: cp.alpha, width: 1.8 },
      },
    ]

    if (showBaseline && baseline_backtest?.curves?.dates?.length && baseline_backtest?.curves?.nav?.length) {
      const bMap = new Map<string, number>()
      baseline_backtest.curves.dates.forEach((d: string, i: number) => bMap.set(d, baseline_backtest.curves.nav[i]))
      const aligned = dates.map((d) => (bMap.has(d) ? bMap.get(d)! : null))
      if (aligned.some((v) => v !== null)) {
        series.push({
          name: `对照策略 (${baseline_backtest.config?.strategy_type || 'baseline'})`,
          type: 'line',
          showSymbol: false,
          connectNulls: true,
          data: aligned,
          itemStyle: { color: cp.baseline },
          lineStyle: { color: cp.baseline, width: 1.3, type: 'dotted' },
        })
      }
    }

    return {
      backgroundColor: 'transparent',
      animationDuration: 500,
      tooltip: {
        trigger: 'axis',
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11.5 },
      },
      legend: { top: 0, right: 8, itemWidth: 14, itemHeight: 8, textStyle: { color: cp.legendText, fontSize: 11 } },
      grid: { left: 46, right: 16, top: 32, bottom: 24 },
      xAxis: { type: 'category', data: dates, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: { type: 'value', scale: true, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      series,
    }
  }, [bt, baseline_backtest, showBaseline, cp])

  const ddOption: echarts.EChartsOption = useMemo(() => {
    if (!bt) return {}
    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11.5 },
      },
      legend: { top: 0, right: 8, itemWidth: 12, itemHeight: 8, textStyle: { color: cp.legendText, fontSize: 11 } },
      grid: { left: 46, right: 44, top: 32, bottom: 24 },
      xAxis: { type: 'category', data: bt.curves?.dates || [], axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: [
        { type: 'value', max: 0, axisLabel: { color: cp.axisLabel, fontSize: 10.5, formatter: (v: number) => `${(v * 100).toFixed(0)}%` }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
        { type: 'value', min: 0, max: 1, axisLabel: { color: cp.axisLabel, fontSize: 10.5, formatter: (v: number) => `${(v * 100).toFixed(0)}%` }, splitLine: { show: false } },
      ],
      series: [
        {
          name: '动态水下回撤',
          type: 'line',
          showSymbol: false,
          data: bt.curves?.drawdown || [],
          itemStyle: { color: cp.drawdown },
          lineStyle: { color: cp.drawdown, width: 1.6 },
          areaStyle: { color: cp.drawdownArea },
        },
        {
          name: '组合仓位暴露',
          type: 'line',
          yAxisIndex: 1,
          showSymbol: false,
          data: bt.curves?.gross_exposure || [],
          itemStyle: { color: cp.primary },
          lineStyle: { color: cp.primary, width: 1.3, type: 'dotted' },
        },
      ],
    }
  }, [bt, cp])

  const annualOption: echarts.EChartsOption = useMemo(() => {
    const rows = bt?.annual_breakdown || []
    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11.5 },
      },
      legend: { top: 0, right: 8, itemWidth: 12, itemHeight: 8, textStyle: { color: cp.legendText, fontSize: 11 } },
      grid: { left: 46, right: 16, top: 32, bottom: 24 },
      xAxis: { type: 'category', data: rows.map((r: any) => String(r.year)), axisLabel: { color: cp.axisLabel, fontSize: 11 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 10.5, formatter: (v: number) => `${v}%` }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      series: [
        {
          name: 'Champion 收益%',
          type: 'bar',
          barMaxWidth: 24,
          data: rows.map((r: any) => Number((r.return * 100).toFixed(1))),
          itemStyle: { color: cp.primary, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: '宽基基准%',
          type: 'bar',
          barMaxWidth: 24,
          data: rows.map((r: any) => Number((r.benchmark_return * 100).toFixed(1))),
          itemStyle: { color: cp.benchmark, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: '超额 Alpha%',
          type: 'bar',
          barMaxWidth: 24,
          data: rows.map((r: any) => Number((r.excess_return * 100).toFixed(1))),
          itemStyle: { color: cp.alpha, borderRadius: [3, 3, 0, 0] },
        },
      ],
    }
  }, [bt, cp])

  // Live Paper Portfolio Allocation Donut Ring (Real Positions + Cash)
  const allocDonutOption: echarts.EChartsOption = useMemo(() => {
    const pos = paper?.positions || []
    const eq = Math.max(1, Number(paper?.equity || 1))
    const cash = Math.max(0, Number(paper?.cash || 0))
    const palette = ['#1B4F9C', '#0F766E', '#2563EB', '#0284C7', '#3B82F6', '#0D9488', '#475569', '#64748B', '#334155', '#1E40AF', '#155E75', '#4B5563']
    const slices: any[] = pos.slice(0, 12).map((p: any, i: number) => ({
      name: `${p.name} (${p.code})`,
      value: Number((Number(p.market_value || 0)).toFixed(0)),
      itemStyle: { color: palette[i % palette.length] },
    }))
    if (cash > 100) {
      slices.push({
        name: '可用现金',
        value: Number(cash.toFixed(0)),
        itemStyle: { color: dark ? '#2D3646' : '#CBD5E1' },
      })
    }
    const grossPct = ((1 - cash / eq) * 100).toFixed(1)
    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item',
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11.5 },
        formatter: (p: any) => `${p.name}<br/>市值: ¥${Number(p.value).toLocaleString()} (${p.percent}%)`,
      },
      title: {
        text: `${grossPct}%`,
        subtext: '实时仓位',
        left: 'center',
        top: '39%',
        textStyle: { fontSize: 18, fontWeight: 700, fontFamily: 'Geist Mono, monospace', color: cp.tooltipText },
        subtextStyle: { fontSize: 11, color: cp.axisLabel },
      },
      series: [
        {
          name: '实时仓位分布',
          type: 'pie',
          radius: ['56%', '82%'],
          center: ['50%', '50%'],
          avoidLabelOverlap: true,
          itemStyle: { borderColor: cp.tooltipBg, borderWidth: 2, borderRadius: 3 },
          label: { show: false },
          emphasis: { scale: true, scaleSize: 5 },
          data: slices,
        },
      ],
    }
  }, [paper, cp, dark])

  // 120-Day 5-Index Style Rotation Multi-Line Chart
  const styleLineOption: echarts.EChartsOption = useMemo(() => {
    const dates = indexCompare?.dates || []
    const sMap = indexCompare?.series || {}
    const order = [
      { code: '000300', color: cp.primary },
      { code: '000905', color: cp.alpha },
      { code: '000852', color: '#D97706' },
      { code: '399006', color: '#D12F2F' },
      { code: '000688', color: '#64748B' },
    ]
    const series = order
      .filter((o) => sMap[o.code])
      .map((o) => ({
        name: sMap[o.code].name,
        type: 'line' as const,
        showSymbol: false,
        data: sMap[o.code].values,
        itemStyle: { color: o.color },
        lineStyle: { color: o.color, width: o.code === '000300' || o.code === '000852' ? 1.9 : 1.3 },
      }))
    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11 },
        valueFormatter: (v: any) => `${Number(v) > 0 ? '+' : ''}${Number(v).toFixed(1)}%`,
      },
      legend: { top: 0, left: 0, itemWidth: 8, itemHeight: 5, itemGap: 5, textStyle: { color: cp.legendText, fontSize: 9.5 } },
      grid: { left: 38, right: 10, top: 34, bottom: 20 },
      xAxis: { type: 'category', data: dates.map((d: string) => d.slice(5)), axisLabel: { color: cp.axisLabel, fontSize: 9.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 9.5, formatter: (v: number) => `${v}%` }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      series,
    }
  }, [indexCompare, cp])

  const indOption: echarts.EChartsOption = useMemo(() => {
    const list = (bt?.industry_exposure || []).slice(0, 8)
    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: cp.tooltipBg,
        borderColor: cp.tooltipBorder,
        textStyle: { color: cp.tooltipText, fontSize: 11.5 },
      },
      grid: { left: 72, right: 18, top: 8, bottom: 22 },
      xAxis: {
        type: 'value',
        axisLabel: { color: cp.axisLabel, fontSize: 10.5, formatter: (v: number) => `${(v * 100).toFixed(0)}%` },
        splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } },
      },
      yAxis: { type: 'category', data: [...list].reverse().map((x: any) => x.industry), axisLabel: { color: cp.legendText, fontSize: 11 } },
      series: [
        {
          type: 'bar',
          barMaxWidth: 14,
          data: [...list].reverse().map((x: any) => x.weight),
          itemStyle: { color: cp.primary, borderRadius: [0, 3, 3, 0] },
        },
      ],
    }
  }, [bt, cp])

  if (!overview) {
    return (
      <div className="space-y-3.5" aria-busy="true">
        <div className="panel p-4"><div className="skeleton h-[72px] w-full" /></div>
        <div className="ribbon-strip grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 divide-x divide-[var(--border-hairline)]">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="ribbon-cell space-y-2">
              <div className="skeleton h-3 w-20" />
              <div className="skeleton h-5 w-28" />
              <div className="skeleton h-3 w-24" />
            </div>
          ))}
        </div>
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-3.5">
          <div className="xl:col-span-8 panel p-4"><div className="skeleton h-[320px] w-full" /></div>
          <div className="xl:col-span-4 panel p-4"><div className="skeleton h-[320px] w-full" /></div>
        </div>
      </div>
    )
  }

  const { data, market_pulse, gpu, scheduler, stats, top_factors, recent_runs, champion, risk_radar } = overview
  const idxOrder = ['000300', '000905', '000852', '399006', '000688']
  const indexQuotes = idxOrder.map((k) => data?.index_quotes?.[k]).filter(Boolean) as any[]
  const rrSum = risk_radar?.summary || { red: 0, amber: 0, green: 0, total: 0 }

  return (
    <div className="space-y-3.5">
      {/* Bespoke Art-Directed Quantitative Command Strip (Swiss Topographic Yield Surface) */}
      <section className="panel relative overflow-hidden">
        <img
          src="/assets/quant-banner.jpg"
          alt=""
          className={`absolute inset-y-0 right-0 h-full w-[52%] object-cover object-right pointer-events-none select-none ${
            dark ? 'opacity-20 mix-blend-screen' : 'opacity-95'
          }`}
        />
        <div
          className="relative z-10 px-4 py-3 flex flex-wrap items-center justify-between gap-3"
          style={{
            background: dark
              ? 'linear-gradient(90deg, var(--bg-surface) 56%, transparent 100%)'
              : 'linear-gradient(90deg, #FFFFFF 52%, rgba(255,255,255,0.72) 72%, rgba(255,255,255,0.0) 100%)',
          }}
        >
          <div className="flex items-center gap-3.5 min-w-0">
            <img
              src="/assets/alpha-prism.jpg"
              alt="AlphaForge Engine"
              className="w-12 h-12 rounded-[6px] border border-line object-cover shrink-0 shadow-sm"
            />
            <div className="min-w-0">
              <div className="flex items-center gap-2.5 flex-wrap">
                <h1 className="text-[15px] font-semibold text-ink tracking-[-0.01em] truncate">
                  主策略：多因子三核集成
                </h1>
                <span className="text-[12px] font-mono text-accent font-medium">
                  中证 1800 核心池 ({data?.n_stocks} 只) · 截至 {data?.date_end}
                </span>
              </div>
              <p className="text-[12px] text-sub mt-0.5 truncate">
                次日开盘撮合 · 月度低换手调仓 · 行业与市值双中性化 · 个股 14% 止损风控
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button onClick={() => onNavigate('lab')} className="btn-primary py-1.5 px-3">
              <Cpu className="w-3.5 h-3.5" /> GPU 自动挖掘
            </button>
            <button onClick={() => onNavigate('paper')} className="btn-secondary py-1.5 px-3">
              模拟盘与风控 <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </section>

      {/* Unified Hairline 6-Column Executive Ribbon (Zero Truncation) */}
      <section className="ribbon-strip grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 divide-y md:divide-y-0 md:divide-x divide-[var(--border-hairline)]">
        <KpiStrip
          label="模拟盘总资产"
          value={fmtMoney(paper?.equity)}
          sub={`收益 ${fmtPct(paper?.total_return, 2, true)} · ${paper?.positions_count || 0}只`}
          valCls={pnlColor(paper?.total_return, cnColor)}
        />
        <KpiStrip
          label="Champion 年化 / 夏普"
          value={bt ? `${fmtPct(bt.metrics?.cagr, 1, true)} / ${fmtNum(bt.metrics?.sharpe, 2)}` : '—'}
          sub={bt ? `回撤 ${fmtPct(bt.metrics?.max_dd, 1)} · ${fmtNum(bt.metrics?.ann_turnover, 1)}x` : '待运行'}
          valCls={bt ? pnlColor(bt.metrics?.cagr, cnColor) : 'text-sub'}
        />
        <KpiStrip
          label="样本外超额 Alpha"
          value={bt ? fmtPct(bt.metrics?.excess_cagr, 2, true) : '—'}
          sub={champion?.model_summary ? `OOS ICIR ${fmtNum(champion.model_summary.ann_icir, 2)}` : `单票上限 ${fmtPct(bt?.metrics?.max_single_weight_observed, 1)}`}
          valCls={bt ? pnlColor(bt.metrics?.excess_cagr, cnColor) : 'text-sub'}
        />
        <KpiStrip
          label="核心股票池"
          value={`${data?.n_stocks || 0} 只股票`}
          sub={`${data?.n_industries || 0} 行业 · ${data?.n_financial_quarters || 0} 季财报`}
        />
        <KpiStrip
          label="因子库与模型"
          value={`${stats?.total_factors || 0} 因子 · ${stats?.total_models || 0} 模型`}
          sub={`有效 A级 ${stats?.grade_counts?.A || 0} · B级 ${stats?.grade_counts?.B || 0}`}
        />
        <KpiStrip
          label="本地算力与定时"
          value={gpu?.available ? `${gpu.name.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '')}` : 'CPU'}
          sub={`${gpu?.vram_total_gb || 0}GB · ${scheduler?.enabled ? scheduler.run_time : '暂停'}`}
          valCls={gpu?.available ? 'text-accent' : 'text-sub'}
        />
      </section>

      {/* Main Split Deck (8/4 Visual-First Institutional Layout) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3.5">
        {/* Left 8 Cols: Multi-View Equity/Drawdown/Annual Chart + Live Portfolio Donut + Sector Exposure */}
        <div className="xl:col-span-8 space-y-3.5">
          <div className="panel">
            <div className="panel-header">
              <div className="flex items-center gap-2 min-w-0">
                <Trophy className="w-4 h-4 text-accent shrink-0" />
                <span className="whitespace-nowrap">Champion 净值与超额 Alpha</span>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <div className="seg-group text-[11px]">
                  <button
                    onClick={() => setChartTab('nav')}
                    className={`seg-item py-0.5 px-2.5 text-[11px] ${chartTab === 'nav' ? 'seg-item-active' : ''}`}
                  >
                    净值折线
                  </button>
                  <button
                    onClick={() => setChartTab('dd')}
                    className={`seg-item py-0.5 px-2.5 text-[11px] ${chartTab === 'dd' ? 'seg-item-active' : ''}`}
                  >
                    回撤仓位
                  </button>
                  <button
                    onClick={() => setChartTab('annual')}
                    className={`seg-item py-0.5 px-2.5 text-[11px] ${chartTab === 'annual' ? 'seg-item-active' : ''}`}
                  >
                    分年度柱图
                  </button>
                </div>
                {chartTab === 'nav' && baseline_backtest && (
                  <button
                    onClick={() => setShowBaseline((v) => !v)}
                    className={`px-2 py-1 rounded-[4px] border text-[11px] font-medium transition-[border-color,color] duration-150 ${
                      showBaseline ? 'border-[var(--accent-border)] text-accent bg-[var(--accent-soft)]' : 'border-line text-muted'
                    }`}
                  >
                    对照线
                  </button>
                )}
                <button onClick={() => onNavigate('backtest')} className="btn-secondary py-1 px-2 text-[11.5px]">
                  回测归因 <ArrowUpRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
            <div className="panel-body">
              {bt ? (
                <EChartBox
                  option={chartTab === 'nav' ? equityOption : chartTab === 'dd' ? ddOption : annualOption}
                  height={305}
                />
              ) : (
                <div className="h-[305px] flex items-center justify-center text-xs text-muted">暂无回测记录</div>
              )}
            </div>
          </div>

          {/* Visual Portfolio Deck: Live Paper Position Donut Ring + Industry Exposure Bar */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
            <div className="panel">
              <div className="panel-header">
                <span className="inline-flex items-center gap-1.5">
                  <PieChart className="w-4 h-4 text-accent" />
                  实时模拟盘仓位分布 ({paper?.positions_count || 0}只)
                </span>
                <button onClick={() => onNavigate('paper')} className="text-[11.5px] text-accent hover:underline font-normal">
                  实盘明细 →
                </button>
              </div>
              <div className="panel-body grid grid-cols-12 gap-2 items-center">
                <div className="col-span-6">
                  <EChartBox option={allocDonutOption} height={195} />
                </div>
                <div className="col-span-6 space-y-1 max-h-[195px] overflow-y-auto pr-1 text-[11.5px]">
                  {(paper?.positions || []).slice(0, 7).map((p: any) => (
                    <button
                      key={p.code}
                      onClick={() => onInspectStock(p.code)}
                      className="w-full flex items-center justify-between gap-1.5 px-2 py-1 rounded-[4px] hover:bg-[var(--bg-hover)] text-left transition-[background-color] duration-150"
                      title={`${p.code} ${p.name} (${p.industry})`}
                    >
                      <span className="truncate text-ink font-medium">{p.name}</span>
                      <span className="font-mono tabular-nums shrink-0 flex items-center gap-1.5 text-[11px]">
                        <span className="text-sub">{fmtPct(p.weight, 1)}</span>
                        <span className={pnlColor(p.unrealized_pnl_pct, cnColor)}>{fmtPct(p.unrealized_pnl_pct, 1, true)}</span>
                      </span>
                    </button>
                  ))}
                  {!(paper?.positions?.length) && (
                    <div className="text-xs text-muted text-center py-6">当前空仓，点击一键调仓建仓</div>
                  )}
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <span>期末行业敞口分布</span>
                <button onClick={() => onNavigate('backtest')} className="text-[11.5px] text-accent hover:underline font-normal">
                  策略对照
                </button>
              </div>
              <div className="panel-body">
                {bt?.industry_exposure?.length ? (
                  <EChartBox option={indOption} height={195} />
                ) : (
                  <div className="h-[195px] flex items-center justify-center text-xs text-muted">当前空仓或待回测</div>
                )}
              </div>
            </div>
          </div>

          {/* Strategy Comparison Matrix */}
          <div className="panel">
            <div className="panel-header">
              <span>近期策略回测对照表</span>
              <button onClick={() => onNavigate('backtest')} className="text-[11.5px] text-accent hover:underline font-normal">
                全部记录
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>策略</th>
                    <th className="text-right">年化收益</th>
                    <th className="text-right">超额 Alpha</th>
                    <th className="text-right">夏普比率</th>
                    <th className="text-right">最大回撤</th>
                    <th className="text-right">年化换手</th>
                  </tr>
                </thead>
                <tbody>
                  {(recent_runs || []).slice(0, 5).map((r: any) => (
                    <tr key={r.run_id}>
                      <td className="font-mono text-ink">{r.config?.strategy_type} · {r.config?.rebalance_freq}</td>
                      <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(r.metrics?.cagr, cnColor)}`}>
                        {fmtPct(r.metrics?.cagr, 1, true)}
                      </td>
                      <td className={`text-right font-mono tabular-nums ${pnlColor(r.metrics?.excess_cagr, cnColor)}`}>
                        {fmtPct(r.metrics?.excess_cagr, 1, true)}
                      </td>
                      <td className="text-right font-mono tabular-nums font-semibold text-accent">{fmtNum(r.metrics?.sharpe, 2)}</td>
                      <td className="text-right font-mono tabular-nums text-sub">{fmtPct(r.metrics?.max_dd, 1)}</td>
                      <td className="text-right font-mono tabular-nums text-sub">{fmtNum(r.metrics?.ann_turnover, 1)}x</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Right 4 Cols: 5-Index Style Rotation Chart + Breadth + Risk Radar + Top OOS Alpha Tape */}
        <div className="xl:col-span-4 space-y-3.5">
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5">
                <TrendingUp className="w-4 h-4 text-accent" />
                五大宽基风格轮动 ({data?.date_end})
              </span>
              <button onClick={() => onNavigate('market')} className="text-[11.5px] text-accent hover:underline font-normal">
                个股K线
              </button>
            </div>
            {/* Live 120-Day Multi-Index Style Rotation Line Chart */}
            {indexCompare?.dates?.length > 10 && (
              <div className="px-3 pt-2.5 pb-1 border-b border-line">
                <EChartBox option={styleLineOption} height={165} />
              </div>
            )}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-px bg-[var(--border-hairline)]">
              {indexQuotes.map((q) => (
                <div key={q.code} className="p-2 bg-surface">
                  <div className="text-[10.5px] text-sub flex justify-between">
                    <span className="font-medium">{q.name}</span>
                    <span className="font-mono text-muted">{q.code}</span>
                  </div>
                  <div className={`text-[13.5px] font-semibold font-mono tabular-nums mt-0.5 ${pnlColor(q.ret1, cnColor)}`}>
                    {fmtNum(q.close, 1)}
                  </div>
                  <div className="flex items-center justify-between mt-0.5">
                    <span className={`text-[10.5px] font-mono tabular-nums font-medium ${pnlColor(q.ret1, cnColor)}`}>
                      {fmtPct(q.ret1, 2, true)}
                    </span>
                    {Array.isArray(q.sparkline) && q.sparkline.length > 3 && (
                      <CardSpark data={q.sparkline} color={pnlHex(q.ret1, cnColor)} />
                    )}
                  </div>
                </div>
              ))}
            </div>
            {market_pulse && (
              <div className="px-3 py-2.5 border-t border-line bg-surface-2 space-y-1.5 text-[11px] font-mono">
                <div className="flex items-center justify-between">
                  <span className="text-sub">
                    涨 <span className={`font-semibold ${cnColor ? 'text-[#D12F2F]' : 'text-[#0E8A5D]'}`}>{market_pulse.advancers}</span>
                    {' / '}跌 <span className={`font-semibold ${cnColor ? 'text-[#0E8A5D]' : 'text-[#D12F2F]'}`}>{market_pulse.decliners}</span>
                    {' · '}涨停 <span className="text-accent font-semibold">{market_pulse.limit_up}</span>
                    {' / '}跌停 <span className="text-sub">{market_pulse.limit_down}</span>
                  </span>
                  <span className="text-ink font-medium">{market_pulse.total_amount_yi}亿</span>
                </div>
                <div className="w-full h-1.5 rounded-full overflow-hidden flex bg-[var(--border-hairline)]">
                  <div
                    style={{
                      width: `${(market_pulse.advancers / Math.max(1, market_pulse.advancers + market_pulse.decliners)) * 100}%`,
                      backgroundColor: pnlHex(1, cnColor),
                    }}
                  />
                  <div className="flex-1" style={{ backgroundColor: pnlHex(-1, cnColor) }} />
                </div>
                {market_pulse.top_industries?.length > 0 && (
                  <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[11px] font-sans">
                    {market_pulse.top_industries.slice(0, 4).map((ind: any) => (
                      <span key={ind.industry} className="text-sub">
                        {ind.industry} <span className={`font-mono font-medium ${pnlColor(ind.ret, cnColor)}`}>{fmtPct(ind.ret, 1, true)}</span>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Holdings Event & Black-Swan Risk Radar Strip */}
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5">
                {rrSum.red > 0 ? (
                  <ShieldAlert className="w-4 h-4 text-[#D12F2F]" />
                ) : (
                  <ShieldCheck className="w-4 h-4 text-[#0E8A5D]" />
                )}
                持仓黑天鹅事件雷达 ({rrSum.total}只监控)
              </span>
              <button onClick={() => onNavigate('paper')} className="text-[11.5px] text-accent hover:underline font-normal">
                实时扫描 →
              </button>
            </div>
            <div className="panel-body py-2.5 flex items-center justify-between text-[11.5px]">
              <div className="flex items-center gap-2 font-mono">
                <span className="px-2 py-0.5 rounded-[3px] risk-red font-medium">高危 {rrSum.red}</span>
                <span className="px-2 py-0.5 rounded-[3px] risk-amber font-medium">关注 {rrSum.amber}</span>
                <span className="px-2 py-0.5 rounded-[3px] risk-green font-medium">正常 {rrSum.green}</span>
              </div>
              <span className="text-[11px] text-muted">业绩预告与跌停风控</span>
            </div>
          </div>

          {/* Top OOS Alpha Factor Tape */}
          <div className="panel">
            <div className="panel-header">
              <span>样本外有效因子排行 (OOS)</span>
              <button onClick={() => onNavigate('ml')} className="text-[11.5px] text-accent hover:underline font-normal">
                因子库 ({stats?.total_factors})
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>级别 / 因子</th>
                    <th className="text-right">OOS IC</th>
                    <th className="text-right">ICIR</th>
                    <th className="text-right">Q5−Q1</th>
                  </tr>
                </thead>
                <tbody>
                  {(top_factors || []).slice(0, 8).map((f: any) => (
                    <tr key={f.id} onClick={() => onInspectFactor(f.id)} className="cursor-pointer">
                      <td className="max-w-[140px] truncate">
                        <span className={`px-1 py-0.2 rounded-[3px] text-[10px] font-mono font-bold mr-1 ${gradeBadgeClass(f.metrics?.grade)}`}>
                          {f.metrics?.grade}
                        </span>
                        <span className="text-ink" title={`${f.name} | ${f.formula}`}>{f.name}</span>
                      </td>
                      <td className={`text-right font-mono tabular-nums ${pnlColor(f.metrics?.oos_ic, cnColor)}`}>
                        {fmtNum(f.metrics?.oos_ic, 3, true)}
                      </td>
                      <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(f.metrics?.oos_icir, cnColor)}`}>
                        {fmtNum(f.metrics?.oos_icir, 2, true)}
                      </td>
                      <td className={`text-right font-mono tabular-nums ${pnlColor(f.metrics?.q5_minus_q1_ann, cnColor)}`}>
                        {fmtPct(f.metrics?.q5_minus_q1_ann, 1, true)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

const KpiStrip: React.FC<{ label: string; value: string; sub: string; valCls?: string }> = ({
  label, value, sub, valCls = 'text-ink',
}) => (
  <div className="ribbon-cell px-3.5 py-2.5">
    <div className="text-[11px] text-sub">{label}</div>
    <div className={`text-[15.5px] font-semibold font-mono tabular-nums tracking-[-0.02em] mt-1 truncate ${valCls}`}>{value}</div>
    <div className="text-[11px] text-muted font-mono mt-0.5 truncate">{sub}</div>
  </div>
)

const CardSpark: React.FC<{ data: number[]; color: string }> = ({ data, color }) => {
  const w = 40
  const h = 15
  const min = Math.min(...data)
  const max = Math.max(...data)
  const span = max - min || 1
  const pts = data
    .map((v, i) => `${((i / (data.length - 1)) * w).toFixed(1)},${(h - 1 - ((v - min) / span) * (h - 2)).toFixed(1)}`)
    .join(' ')
  return (
    <svg width={w} height={h} className="overflow-visible shrink-0 opacity-90">
      <polyline fill="none" stroke={color} strokeWidth="1.5" points={pts} />
    </svg>
  )
}
