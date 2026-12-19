import React from 'react'
import type * as echarts from 'echarts'
import { EChartBox } from './EChartBox'
import { fmtNum, fmtPct, getChartPalette, gradeBadgeClass, pnlColor, pnlHex } from '../api'

interface Props {
  title?: string
  formula?: string
  evaluation: any
  cnColor: boolean
  dark?: boolean
}

export const FactorTearsheet: React.FC<Props> = ({ title, formula, evaluation, cnColor, dark = false }) => {
  if (!evaluation) return null

  const cp = getChartPalette(dark)
  const upHex = pnlHex(1, cnColor)
  const dnHex = pnlHex(-1, cnColor)
  const qColors = ['#94A3B8', '#64748B', '#475569', cp.alpha, cp.primary]

  const tooltip = {
    trigger: 'axis' as const,
    backgroundColor: cp.tooltipBg,
    borderColor: cp.tooltipBorder,
    textStyle: { color: cp.tooltipText, fontSize: 11.5 },
  }

  const cumOption: echarts.EChartsOption = {
    backgroundColor: 'transparent',
    tooltip,
    legend: { top: 0, right: 8, itemWidth: 12, itemHeight: 8, textStyle: { color: cp.legendText, fontSize: 11 } },
    grid: { left: 46, right: 46, top: 30, bottom: 24 },
    xAxis: { type: 'category', data: evaluation.cum_ic?.dates || [], axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
    yAxis: [
      { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { show: false } },
    ],
    series: [
      {
        name: '累计 RankIC',
        type: 'line',
        data: evaluation.cum_ic?.values || [],
        showSymbol: false,
        itemStyle: { color: cp.primary },
        lineStyle: { color: cp.primary, width: 2 },
        areaStyle: { color: cp.primaryAreaTop },
      },
      {
        name: '60D滚动均值',
        type: 'line',
        yAxisIndex: 1,
        data: evaluation.cum_ic?.rolling_60d || [],
        showSymbol: false,
        itemStyle: { color: cp.alpha },
        lineStyle: { color: cp.alpha, width: 1.3, type: 'dashed' },
      },
    ],
  }

  const qCurves = evaluation.quantiles?.curves || {}
  const quantileOption: echarts.EChartsOption = {
    backgroundColor: 'transparent',
    tooltip,
    legend: { top: 0, left: 0, itemWidth: 10, itemHeight: 6, itemGap: 8, textStyle: { color: cp.legendText, fontSize: 10.5 } },
    grid: { left: 44, right: 14, top: 30, bottom: 24 },
    xAxis: { type: 'category', data: evaluation.quantiles?.dates || [], axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
    yAxis: { type: 'value', scale: true, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
    series: ['Q1', 'Q2', 'Q3', 'Q4', 'Q5'].map((q, idx) => ({
      name: `${q} ${fmtPct(evaluation.quantiles?.ann_returns?.[q], 1, true)}`,
      type: 'line',
      data: qCurves[q] || [],
      showSymbol: false,
      itemStyle: { color: qColors[idx] },
      lineStyle: { color: qColors[idx], width: idx === 4 ? 2.2 : idx === 0 ? 1.6 : 1.1 },
    })),
  }

  const yearlyOption: echarts.EChartsOption = {
    backgroundColor: 'transparent',
    tooltip,
    grid: { left: 44, right: 12, top: 18, bottom: 24 },
    xAxis: { type: 'category', data: (evaluation.yearly || []).map((y: any) => y.year), axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
    yAxis: { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
    series: [
      {
        name: '年度 Mean IC',
        type: 'bar',
        barMaxWidth: 26,
        data: (evaluation.yearly || []).map((y: any) => ({
          value: y.mean_ic,
          itemStyle: { color: y.mean_ic >= 0 ? upHex : dnHex, borderRadius: [2, 2, 0, 0] },
        })),
      },
    ],
  }

  const decayOption: echarts.EChartsOption = {
    backgroundColor: 'transparent',
    tooltip,
    grid: { left: 44, right: 12, top: 18, bottom: 24 },
    xAxis: { type: 'category', data: (evaluation.ic_decay || []).map((d: any) => `${d.horizon}D`), axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
    yAxis: { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
    series: [
      {
        name: 'ICIR',
        type: 'bar',
        barMaxWidth: 28,
        data: (evaluation.ic_decay || []).map((d: any) => ({
          value: d.icir,
          itemStyle: { color: d.icir >= 0 ? cp.primary : dnHex, borderRadius: [2, 2, 0, 0] },
        })),
      },
    ],
  }

  return (
    <div className="space-y-3">
      <div className="panel p-3.5 flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className={`px-1.5 py-0.5 rounded-[3px] text-[10.5px] font-mono font-bold ${gradeBadgeClass(evaluation.grade)}`}>
              {evaluation.grade}
            </span>
            {title && <span className="text-[13px] font-semibold text-ink">{title}</span>}
            <span className="text-[11px] text-sub font-mono">
              {evaluation.label_mode === 'open' ? 'T+1 Open' : 'Close'} · {evaluation.horizon}D · {evaluation.neutralize_liq ? '行业+市值中性化' : '原始截面'}
            </span>
          </div>
          {formula && <div className="font-mono text-[11.5px] text-accent break-all">{formula}</div>}
          <div className="text-[11.5px] text-sub">{evaluation.verdict}</div>
        </div>
        <div className="flex items-center gap-4 text-[11.5px] font-mono tabular-nums text-ink">
          <div><span className="text-muted mr-1">正年</span>{evaluation.positive_years}/{evaluation.total_years}</div>
          <div><span className="text-muted mr-1">覆盖</span>{fmtPct(evaluation.coverage, 1)}</div>
          <div><span className="text-muted mr-1">AC(1)</span>{fmtNum(evaluation.autocorr_1d, 3)}</div>
        </div>
      </div>

      <section className="ribbon-strip grid grid-cols-3 lg:grid-cols-6 divide-x divide-[var(--border-hairline)]">
        <MetricCell label="样本内 IC" sub={`≤${evaluation.train_end}`} val={fmtNum(evaluation.train?.mean_ic, 4, true)} cls={pnlColor(evaluation.train?.mean_ic, cnColor)} />
        <MetricCell label="样本外 IC" sub={`≥${evaluation.oos_start}`} val={fmtNum(evaluation.oos?.mean_ic, 4, true)} cls={pnlColor(evaluation.oos?.mean_ic, cnColor)} />
        <MetricCell label="样本外 ICIR" sub={`年化 ${fmtNum(evaluation.oos?.ann_icir, 2)}`} val={fmtNum(evaluation.oos?.icir, 3, true)} cls={pnlColor(evaluation.oos?.icir, cnColor)} />
        <MetricCell label="HAC t-stat" sub={`p=${fmtNum(evaluation.oos?.p_value_hac, 3)}`} val={fmtNum(evaluation.oos?.t_stat_hac, 2, true)} cls="text-ink" />
        <MetricCell label="分层单调性" sub="Q1→Q5" val={fmtNum(evaluation.quantiles?.monotonicity, 2, true)} cls="text-ink" />
        <MetricCell label="Q5−Q1 年化" sub="五分位多空" val={fmtPct(evaluation.quantiles?.q5_minus_q1_ann, 2, true)} cls={pnlColor(evaluation.quantiles?.q5_minus_q1_ann, cnColor)} />
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="panel">
          <div className="panel-header"><span>累计 RankIC 与 60D 滚动均值</span></div>
          <div className="panel-body"><EChartBox option={cumOption} height={225} /></div>
        </div>
        <div className="panel">
          <div className="panel-header"><span>五分位分层净值曲线 (Q1 → Q5)</span></div>
          <div className="panel-body"><EChartBox option={quantileOption} height={225} /></div>
        </div>
        <div className="panel">
          <div className="panel-header"><span>分年度 Mean RankIC</span></div>
          <div className="panel-body"><EChartBox option={yearlyOption} height={185} /></div>
        </div>
        <div className="panel">
          <div className="panel-header"><span>多周期预测衰减 (ICIR)</span></div>
          <div className="panel-body"><EChartBox option={decayOption} height={185} /></div>
        </div>
      </div>
    </div>
  )
}

const MetricCell: React.FC<{ label: string; sub: string; val: string; cls: string }> = ({ label, sub, val, cls }) => (
  <div className="ribbon-cell">
    <div className="text-[11px] text-sub flex justify-between gap-1">
      <span>{label}</span>
      <span className="font-mono text-muted">{sub}</span>
    </div>
    <div className={`text-[15px] font-semibold font-mono tabular-nums mt-0.5 ${cls}`}>{val}</div>
  </div>
)
