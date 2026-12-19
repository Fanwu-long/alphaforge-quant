import React, { useEffect, useMemo, useState } from 'react'
import type * as echarts from 'echarts'
import { History, Play } from 'lucide-react'
import { apiGet, apiPost, fmtMoney, fmtNum, fmtPct, getChartPalette, pnlColor, pnlHex } from '../api'
import { EChartBox } from '../components/EChartBox'

interface Props {
  factors: any[]
  models: any[]
  runs: any[]
  cnColor: boolean
  dark?: boolean
  preselectedModelId?: string | null
  initialBacktest?: any
  onBacktestCompleted: (bt: any) => void
  onInspectStock: (code: string) => void
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}

export const BacktestView: React.FC<Props> = ({
  factors,
  models,
  runs,
  cnColor,
  dark = false,
  preselectedModelId,
  initialBacktest,
  onBacktestCompleted,
  onInspectStock,
  onToast,
}) => {
  const [strategyType, setStrategyType] = useState<'alpha_model' | 'single_factor' | 'dual_ma'>(
    models.length ? 'alpha_model' : 'single_factor'
  )
  const [sourceId, setSourceId] = useState(preselectedModelId || models[0]?.id || factors[0]?.id || '')
  const [startDate, setStartDate] = useState('2022-01-01')
  const [endDate, setEndDate] = useState('2026-12-31')
  const [initialCash, setInitialCash] = useState(200000)
  const [topK, setTopK] = useState(12)
  const [maxSingleWeight, setMaxSingleWeight] = useState(0.12)
  const [maxIndustryWeight, setMaxIndustryWeight] = useState(0.25)
  const [volTarget, setVolTarget] = useState(0.0)
  const [stopLossPct, setStopLossPct] = useState(0.14)
  const [weighting, setWeighting] = useState<'inv_vol' | 'equal'>('inv_vol')
  const [rebalFreq, setRebalFreq] = useState<'biweekly' | 'weekly' | 'monthly' | 'daily'>('monthly')
  const [scoreSmoothing, setScoreSmoothing] = useState(10)
  const [sellBuffer, setSellBuffer] = useState(48)
  const [minHoldDays, setMinHoldDays] = useState(10)
  const [maxTurnoverNames, setMaxTurnoverNames] = useState(3)
  const [execPrice, setExecPrice] = useState<'next_open' | 'close'>('next_open')
  const [indexGate, setIndexGate] = useState(false)
  const [ddHalt, setDdHalt] = useState(0.20)
  const [benchmark, setBenchmark] = useState<'000300' | '000905' | '000852' | '399006' | '000688'>('000300')

  const [running, setRunning] = useState(false)
  const [bt, setBt] = useState<any>(initialBacktest || null)
  const [tradeFilter, setTradeFilter] = useState<'ALL' | 'BUY' | 'SELL'>('ALL')

  const cp = getChartPalette(dark)

  useEffect(() => {
    if (preselectedModelId) {
      setStrategyType('alpha_model')
      setSourceId(preselectedModelId)
    }
  }, [preselectedModelId])

  useEffect(() => {
    if (!bt && initialBacktest) setBt(initialBacktest)
  }, [initialBacktest])

  const handleStrategyChange = (st: 'alpha_model' | 'single_factor' | 'dual_ma') => {
    setStrategyType(st)
    if (st === 'alpha_model') setSourceId(models[0]?.id || '')
    else if (st === 'single_factor') setSourceId(factors[0]?.id || '')
    else setSourceId('')
  }

  const runBacktest = async () => {
    setRunning(true)
    try {
      const res = await apiPost('/api/backtest/run', {
        strategy_type: strategyType,
        source_id: sourceId,
        start_date: startDate,
        end_date: endDate,
        initial_cash: initialCash,
        top_k: topK,
        max_single_weight: maxSingleWeight,
        max_industry_weight: maxIndustryWeight,
        vol_target: volTarget,
        stop_loss_pct: stopLossPct,
        weighting,
        rebalance_freq: rebalFreq,
        score_smoothing: scoreSmoothing,
        sell_rank_buffer: sellBuffer,
        min_hold_days: minHoldDays,
        max_turnover_names: maxTurnoverNames,
        execution_price: execPrice,
        index_gate: indexGate,
        dd_halt: ddHalt,
        benchmark,
      })
      setBt(res.backtest)
      onBacktestCompleted(res.backtest)
      onToast(`回测完成: CAGR ${fmtPct(res.backtest.metrics.cagr, 1, true)} | Alpha ${fmtPct(res.backtest.metrics.excess_cagr, 1, true)} | Sharpe ${fmtNum(res.backtest.metrics.sharpe, 2)}`, 'ok')
    } catch (e: any) {
      onToast(`回测失败: ${e.message}`, 'err')
    } finally {
      setRunning(false)
    }
  }

  const equityOption: echarts.EChartsOption = useMemo(() => {
    if (!bt) return {}
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      legend: { top: 0, right: 8, itemWidth: 12, itemHeight: 8, textStyle: { color: cp.legendText, fontSize: 11 } },
      grid: { left: 46, right: 16, top: 30, bottom: 24 },
      xAxis: { type: 'category', data: bt.curves?.dates || [], axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: { type: 'value', scale: true, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      series: [
        { name: '策略净值', type: 'line', showSymbol: false, data: bt.curves?.nav || [], itemStyle: { color: cp.primary }, lineStyle: { color: cp.primary, width: 2.2 }, areaStyle: { color: cp.primaryAreaTop } },
        { name: `基准(${bt.config?.benchmark})`, type: 'line', showSymbol: false, data: bt.curves?.benchmark_nav || [], itemStyle: { color: cp.benchmark }, lineStyle: { color: cp.benchmark, width: 1.4, type: 'dashed' } },
        { name: '超额Alpha', type: 'line', showSymbol: false, data: bt.curves?.excess_nav || [], itemStyle: { color: cp.alpha }, lineStyle: { color: cp.alpha, width: 1.7 } },
      ],
    }
  }, [bt, cp])

  const ddOption: echarts.EChartsOption = useMemo(() => {
    if (!bt) return {}
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      legend: { top: 0, right: 8, itemWidth: 10, itemHeight: 6, textStyle: { color: cp.legendText, fontSize: 11 } },
      grid: { left: 44, right: 40, top: 30, bottom: 24 },
      xAxis: { type: 'category', data: bt.curves?.dates || [], axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: [
        { type: 'value', max: 0, axisLabel: { color: cp.axisLabel, fontSize: 10.5, formatter: (v: number) => `${(v * 100).toFixed(0)}%` }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
        { type: 'value', min: 0, max: 1, axisLabel: { color: cp.axisLabel, fontSize: 10.5, formatter: (v: number) => `${(v * 100).toFixed(0)}%` }, splitLine: { show: false } },
      ],
      series: [
        { name: '动态回撤', type: 'line', showSymbol: false, data: bt.curves?.drawdown || [], itemStyle: { color: cp.drawdown }, lineStyle: { color: cp.drawdown, width: 1.5 }, areaStyle: { color: cp.drawdownArea } },
        { name: '仓位暴露', type: 'line', yAxisIndex: 1, showSymbol: false, data: bt.curves?.gross_exposure || [], itemStyle: { color: cp.primary }, lineStyle: { color: cp.primary, width: 1.2, type: 'dotted' } },
      ],
    }
  }, [bt, cp])

  const heatmapOption: echarts.EChartsOption = useMemo(() => {
    if (!bt?.monthly_heatmap?.length) return {}
    const years = Array.from(new Set<number>(bt.monthly_heatmap.map((x: any) => x.year))).sort()
    const months = ['1M', '2M', '3M', '4M', '5M', '6M', '7M', '8M', '9M', '10M', '11M', '12M']
    const pts = bt.monthly_heatmap.map((x: any) => [x.month - 1, years.indexOf(x.year), Number((x.return * 100).toFixed(1))])
    const hi = pnlHex(1, cnColor)
    const lo = pnlHex(-1, cnColor)
    return {
      backgroundColor: 'transparent',
      tooltip: { position: 'top', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      grid: { left: 46, right: 12, top: 8, bottom: 22 },
      xAxis: { type: 'category', data: months, axisLabel: { color: cp.legendText, fontSize: 10.5 } },
      yAxis: { type: 'category', data: years.map(String), axisLabel: { color: cp.legendText, fontSize: 10.5 } },
      visualMap: { show: false, min: -10, max: 10, inRange: { color: [lo, cp.heatMid, hi] } },
      series: [{ type: 'heatmap', data: pts, label: { show: true, color: dark ? '#F8FAFC' : '#111827', fontSize: 10, formatter: (p: any) => `${p.value[2]}` }, itemStyle: { borderColor: cp.tooltipBg, borderWidth: 2 } }],
    }
  }, [bt, cnColor, cp, dark])

  const trades = useMemo(() => {
    const list = bt?.trades || []
    return tradeFilter === 'ALL' ? list : list.filter((t: any) => t.side === tradeFilter)
  }, [bt, tradeFilter])

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-3.5">
      {/* Left Parameter Rail (3 cols) */}
      <div className="panel xl:col-span-3 h-fit">
        <div className="panel-header"><span>回测执行参数面板</span></div>
        <div className="panel-body space-y-2.5 text-xs">
          <div>
            <label className="text-[11px] text-sub block mb-1">策略驱动源</label>
            <select value={strategyType} onChange={(e) => handleStrategyChange(e.target.value as any)} className="input-field py-1.5">
              <option value="alpha_model">多因子 / GPU AlphaNet 模型</option>
              <option value="single_factor">单因子排序选股</option>
              <option value="dual_ma">经典双均线 (旧基准)</option>
            </select>
          </div>
          {strategyType !== 'dual_ma' && (
            <div>
              <label className="text-[11px] text-sub block mb-1">模型 / 因子</label>
              <select value={sourceId} onChange={(e) => setSourceId(e.target.value)} className="input-field py-1.5">
                {strategyType === 'alpha_model'
                  ? models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)
                  : factors.map((f) => <option key={f.id} value={f.id}>[{f.metrics?.grade}] {f.name}</option>)}
              </select>
            </div>
          )}
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[11px] text-sub block mb-1">开始日期</label>
              <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">结束日期</label>
              <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className="input-field py-1 font-mono" />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[11px] text-sub block mb-1">初始资金 (¥)</label>
              <input type="number" step={50000} value={initialCash} onChange={(e) => setInitialCash(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">基准指数</label>
              <select value={benchmark} onChange={(e) => setBenchmark(e.target.value as any)} className="input-field py-1">
                <option value="000300">沪深300 (000300)</option>
                <option value="000905">中证500 (000905)</option>
                <option value="000852">中证1000 (000852)</option>
                <option value="399006">创业板指 (399006)</option>
                <option value="000688">科创50 (000688)</option>
              </select>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[11px] text-sub block mb-1">持股数 Top-K</label>
              <input type="number" min={3} max={40} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">单票上限权重</label>
              <input type="number" step={0.02} min={0.05} max={0.35} value={maxSingleWeight} onChange={(e) => setMaxSingleWeight(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[11px] text-sub block mb-1">配权方式</label>
              <select value={weighting} onChange={(e) => setWeighting(e.target.value as any)} className="input-field py-1">
                <option value="inv_vol">波动率倒数</option>
                <option value="equal">严格等权</option>
              </select>
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">调仓周期</label>
              <select value={rebalFreq} onChange={(e) => setRebalFreq(e.target.value as any)} className="input-field py-1">
                <option value="monthly">月频调仓</option>
                <option value="biweekly">双周调仓</option>
                <option value="weekly">周频调仓</option>
                <option value="daily">日频调仓</option>
              </select>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <div>
              <label className="text-[11px] text-sub block mb-1">卖出缓冲</label>
              <input type="number" value={sellBuffer} onChange={(e) => setSellBuffer(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">最少持有</label>
              <input type="number" value={minHoldDays} onChange={(e) => setMinHoldDays(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">单次换股</label>
              <input type="number" value={maxTurnoverNames} onChange={(e) => setMaxTurnoverNames(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <div>
              <label className="text-[11px] text-sub block mb-1">行业上限</label>
              <input type="number" step={0.05} min={0} max={1} value={maxIndustryWeight} onChange={(e) => setMaxIndustryWeight(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">目标波动</label>
              <input type="number" step={0.02} min={0} max={0.5} value={volTarget} onChange={(e) => setVolTarget(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">个股止损</label>
              <input type="number" step={0.02} min={0} max={0.4} value={stopLossPct} onChange={(e) => setStopLossPct(Number(e.target.value))} className="input-field py-1 font-mono" />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[11px] text-sub block mb-1">撮合口径</label>
              <select value={execPrice} onChange={(e) => setExecPrice(e.target.value as any)} className="input-field py-1">
                <option value="next_open">T+1 开盘</option>
                <option value="close">收盘对照</option>
              </select>
            </div>
            <div>
              <label className="text-[11px] text-sub block mb-1">打分EMA平滑 / 回撤线</label>
              <div className="flex gap-1">
                <input type="number" step={2} min={0} max={40} value={scoreSmoothing} onChange={(e) => setScoreSmoothing(Number(e.target.value))} className="input-field py-1 font-mono w-1/2" title="EMA平滑天数" />
                <input type="number" step={0.05} min={0} max={0.5} value={ddHalt} onChange={(e) => setDdHalt(Number(e.target.value))} className="input-field py-1 font-mono w-1/2" title="回撤减仓线" />
              </div>
            </div>
          </div>
          <label className="flex items-center gap-2 text-ink cursor-pointer pt-1">
            <input type="checkbox" checked={indexGate} onChange={(e) => setIndexGate(e.target.checked)} className="accent-[var(--accent)]" />
            开启 300/500 周线 MA48 择时门控
          </label>
          <button onClick={runBacktest} disabled={running} className="btn-primary w-full py-2">
            <Play className="w-3.5 h-3.5" /> {running ? '向量化撮合中...' : '运行高仿真回测'}
          </button>

          {runs.length > 0 && (
            <div className="pt-2.5 border-t border-line space-y-1.5">
              <div className="text-[11px] text-sub flex items-center gap-1"><History className="w-3.5 h-3.5" /> 历史回测切换</div>
              <div className="max-h-48 overflow-y-auto space-y-1">
                {runs.slice(0, 8).map((r) => (
                  <button
                    key={r.run_id}
                    onClick={() => apiGet(`/api/backtest/runs/${r.run_id}`).then((x) => setBt(x.backtest))}
                    className={`w-full text-left px-2.5 py-1.5 rounded-[4px] border text-[11px] font-mono flex justify-between transition-[border-color,background-color] duration-150 ${
                      bt?.run_id === r.run_id
                        ? 'bg-[var(--accent-soft)] border-[var(--accent)] text-accent font-semibold'
                        : 'bg-recessed border-line hover:border-[var(--border-strong)] text-ink'
                    }`}
                  >
                    <span className="truncate">{r.config?.strategy_type}</span>
                    <span className={pnlColor(r.metrics?.cagr, cnColor)}>{fmtPct(r.metrics?.cagr, 1, true)}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right 9 Cols: Full Analytics Canvas */}
      <div className="xl:col-span-9 space-y-3.5">
        {bt ? (
          <>
            <section className="ribbon-strip grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-hairline)]">
              <MiniKpi label="年化收益" val={fmtPct(bt.metrics.cagr, 2, true)} sub={`累计 ${fmtPct(bt.metrics.total_return, 1, true)}`} cls={pnlColor(bt.metrics.cagr, cnColor)} />
              <MiniKpi label="超额 Alpha" val={fmtPct(bt.metrics.excess_cagr, 2, true)} sub={`基准 ${fmtPct(bt.metrics.benchmark_cagr, 1, true)}`} cls={pnlColor(bt.metrics.excess_cagr, cnColor)} />
              <MiniKpi label="夏普 / 卡玛" val={`${fmtNum(bt.metrics.sharpe, 2)} / ${fmtNum(bt.metrics.calmar, 2)}`} sub={`索提诺 ${fmtNum(bt.metrics.sortino, 2)}`} cls="text-accent" />
              <MiniKpi label="最大回撤" val={fmtPct(bt.metrics.max_dd, 2)} sub={`水下 ${bt.metrics.max_dd_duration_days}天`} cls="text-ink" />
              <MiniKpi label="换手 / 胜率" val={`${fmtNum(bt.metrics.ann_turnover, 1)}x / ${fmtPct(bt.metrics.win_rate, 0)}`} sub={`盈亏比 ${fmtNum(bt.metrics.profit_factor, 2)}`} cls="text-ink" />
              <MiniKpi label="最大单票占比" val={fmtPct(bt.metrics.max_single_weight_observed, 1)} sub={`总税费 ${fmtMoney(bt.metrics.total_fees)}`} cls="text-ink" />
            </section>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
              <div className="panel lg:col-span-8">
                <div className="panel-header"><span>净值曲线 vs 宽基基准与超额 Alpha</span></div>
                <div className="panel-body"><EChartBox option={equityOption} height={280} /></div>
              </div>
              <div className="panel lg:col-span-4">
                <div className="panel-header"><span>水下回撤与仓位暴露</span></div>
                <div className="panel-body"><EChartBox option={ddOption} height={280} /></div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
              <div className="panel">
                <div className="panel-header"><span>月度收益日历热力图 (%)</span></div>
                <div className="panel-body"><EChartBox option={heatmapOption} height={220} /></div>
              </div>
              <div className="panel">
                <div className="panel-header"><span>分年度 Walk-Forward 绩效归因</span></div>
                <div className="overflow-x-auto">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>年度</th>
                        <th className="text-right">策略</th>
                        <th className="text-right">基准</th>
                        <th className="text-right">超额</th>
                        <th className="text-right">回撤</th>
                        <th className="text-right">夏普</th>
                        <th className="text-right">换手</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(bt.annual_breakdown || []).map((y: any) => (
                        <tr key={y.year}>
                          <td className="font-mono font-medium">{y.year}</td>
                          <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(y.return, cnColor)}`}>{fmtPct(y.return, 1, true)}</td>
                          <td className="text-right font-mono tabular-nums text-sub">{fmtPct(y.benchmark_return, 1, true)}</td>
                          <td className={`text-right font-mono tabular-nums ${pnlColor(y.excess_return, cnColor)}`}>{fmtPct(y.excess_return, 1, true)}</td>
                          <td className="text-right font-mono tabular-nums text-sub">{fmtPct(y.max_dd, 1)}</td>
                          <td className="text-right font-mono tabular-nums">{fmtNum(y.sharpe, 2)}</td>
                          <td className="text-right font-mono tabular-nums text-sub">{fmtNum(y.ann_turnover, 1)}x</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <span>逐笔成交明细 Blotter (共 {bt.metrics.total_trades} 笔 · 点击代码跳转 K 线)</span>
                <div className="seg-group">
                  {(['ALL', 'BUY', 'SELL'] as const).map((f) => (
                    <button key={f} onClick={() => setTradeFilter(f)} className={`seg-item py-0.5 px-2 text-[11px] font-mono ${tradeFilter === f ? 'seg-item-active' : ''}`}>
                      {f}
                    </button>
                  ))}
                </div>
              </div>
              <div className="overflow-x-auto max-h-64 overflow-y-auto">
                <table className="data-table">
                  <thead className="sticky top-0">
                    <tr>
                      <th>日期</th>
                      <th>代码 / 简称</th>
                      <th>方向</th>
                      <th className="text-right">股数</th>
                      <th className="text-right">成交价</th>
                      <th className="text-right">成交额</th>
                      <th className="text-right">平仓盈亏</th>
                      <th>触发原因</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trades.slice(0, 120).map((t: any, i: number) => (
                      <tr key={i}>
                        <td className="font-mono text-sub">{t.date}</td>
                        <td>
                          <button onClick={() => onInspectStock(t.code)} className="font-mono text-accent hover:underline mr-1.5 font-medium">{t.code}</button>
                          <span className="text-ink">{t.name}</span>
                        </td>
                        <td>
                          <span className={`font-mono font-bold text-[11px] ${t.side === 'BUY' ? (cnColor ? 'text-[#D12F2F]' : 'text-[#0E8A5D]') : (cnColor ? 'text-[#0E8A5D]' : 'text-[#D12F2F]')}`}>
                            {t.side}
                          </span>
                        </td>
                        <td className="text-right font-mono tabular-nums">{t.shares}</td>
                        <td className="text-right font-mono tabular-nums">{fmtNum(t.price, 2)}</td>
                        <td className="text-right font-mono tabular-nums text-sub">{fmtMoney(t.notional)}</td>
                        <td className={`text-right font-mono tabular-nums ${t.pnl_pct !== null ? pnlColor(t.pnl_pct, cnColor) : 'text-muted'}`}>
                          {t.pnl_pct === null ? '—' : fmtPct(t.pnl_pct, 2, true)}
                        </td>
                        <td className="text-sub">{t.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        ) : (
          <div className="panel p-12 text-center text-xs text-muted">请在左侧配置参数并点击运行高仿真回测</div>
        )}
      </div>
    </div>
  )
}

const MiniKpi: React.FC<{ label: string; val: string; sub: string; cls: string }> = ({ label, val, sub, cls }) => (
  <div className="ribbon-cell">
    <div className="text-[11px] text-sub">{label}</div>
    <div className={`text-[15.5px] font-semibold font-mono tabular-nums mt-0.5 ${cls}`}>{val}</div>
    <div className="text-[11px] text-muted font-mono mt-0.5 truncate">{sub}</div>
  </div>
)
