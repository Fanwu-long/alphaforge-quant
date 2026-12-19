import React, { useEffect, useMemo, useState } from 'react'
import type * as echarts from 'echarts'
import { Brain, Cpu, Eye, Grid, Layers, Play, Search, Trash2, X } from 'lucide-react'
import { apiDelete, apiGet, apiPost, CATEGORY_LABELS, fmtNum, fmtPct, getChartPalette, gradeBadgeClass, pnlColor } from '../api'
import { EChartBox } from '../components/EChartBox'
import { FactorTearsheet } from '../components/FactorTearsheet'

interface Props {
  factors: any[]
  models: any[]
  gpu: any
  cnColor: boolean
  dark?: boolean
  inspectFactorId: string | null
  onClearInspect: () => void
  onChanged: () => void
  onSendToBacktest: (modelId: string) => void
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}

export const FactorMlView: React.FC<Props> = ({
  factors,
  models,
  cnColor,
  dark = false,
  inspectFactorId,
  onClearInspect,
  onChanged,
  onSendToBacktest,
  onToast,
}) => {
  const [subTab, setSubTab] = useState<'zoo' | 'ml'>(inspectFactorId ? 'zoo' : 'ml')
  const [search, setSearch] = useState('')
  const [cat, setCat] = useState('ALL')
  const [selectedIds, setSelectedIds] = useState<string[]>(() => {
    const byCat: Record<string, any[]> = {}
    factors.forEach((f) => {
      byCat[f.category] = byCat[f.category] || []
      byCat[f.category].push(f)
    })
    const picks: string[] = []
    Object.values(byCat).forEach((arr) => {
      arr.sort((a, b) => Math.abs(b.metrics?.train_icir || 0) - Math.abs(a.metrics?.train_icir || 0))
      arr.slice(0, 2).forEach((x) => picks.push(x.id))
    })
    return picks.slice(0, 12)
  })
  const [corrData, setCorrData] = useState<{ names: string[]; matrix: number[][] } | null>(null)
  const [detailFactor, setDetailFactor] = useState<any>(null)

  const [method, setMethod] = useState<'triple_ensemble' | 'gpu_alphanet' | 'lightgbm' | 'ridge' | 'icir_weight' | 'equal_weight'>('triple_ensemble')
  const [modelName, setModelName] = useState('')
  const [horizon, setHorizon] = useState(10)
  const [neutralize, setNeutralize] = useState(true)
  const [epochs, setEpochs] = useState(28)
  const [training, setTraining] = useState(false)
  const [activeModel, setActiveModel] = useState<any>(models[0] || null)

  const cp = getChartPalette(dark)

  useEffect(() => {
    if (inspectFactorId) {
      setSubTab('zoo')
      apiGet(`/api/factors/${inspectFactorId}/evaluate`).then(setDetailFactor).catch(() => {})
    }
  }, [inspectFactorId])

  useEffect(() => {
    if (!activeModel && models[0]) setActiveModel(models[0])
  }, [models])

  const filteredFactors = useMemo(() => {
    return [...factors]
      .filter((f) => {
        if (cat !== 'ALL' && f.category !== cat) return false
        if (search.trim()) {
          const q = search.toLowerCase()
          return f.name.toLowerCase().includes(q) || f.formula.toLowerCase().includes(q) || f.id.toLowerCase().includes(q)
        }
        return true
      })
      .sort((a, b) => Math.abs(b.metrics?.oos_icir || 0) - Math.abs(a.metrics?.oos_icir || 0))
  }, [factors, cat, search])

  const toggle = (id: string) => setSelectedIds((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]))

  const runCorr = async () => {
    const ids = selectedIds.length >= 2 ? selectedIds : filteredFactors.slice(0, 10).map((f) => f.id)
    try {
      const r = await apiPost('/api/factors/correlation', { factor_ids: ids })
      setCorrData(r)
    } catch (e: any) {
      onToast(`相关性计算失败: ${e.message}`, 'err')
    }
  }

  const trainModel = async () => {
    if (selectedIds.length === 0) return onToast('请至少勾选 1 个因子', 'err')
    setTraining(true)
    try {
      const r = await apiPost('/api/models/train', {
        factor_ids: selectedIds,
        method,
        model_name: modelName.trim() || undefined,
        horizon,
        neutralize_liq: neutralize,
        epochs,
      })
      setActiveModel(r.model)
      setModelName('')
      onToast(`模型「${r.model.name}」训练完成 (OOS ICIR ${fmtNum(r.model.summary?.icir, 3, true)})`, 'ok')
      onChanged()
    } catch (e: any) {
      onToast(`训练失败: ${e.message}`, 'err')
    } finally {
      setTraining(false)
    }
  }

  const bindPaper = async (modelId: string) => {
    try {
      await apiPost('/api/paper/settings', { active_model_id: modelId })
      onToast('已绑定为模拟盘每日自动调仓主策略模型', 'ok')
      onChanged()
    } catch (e: any) {
      onToast(`绑定失败: ${e.message}`, 'err')
    }
  }

  const corrOption: echarts.EChartsOption = useMemo(() => {
    if (!corrData) return {}
    const pts: [number, number, number][] = []
    corrData.matrix.forEach((row, i) => row.forEach((v, j) => pts.push([j, i, Number(v.toFixed(2))])))
    return {
      backgroundColor: 'transparent',
      tooltip: { position: 'top', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      grid: { left: 120, right: 20, top: 12, bottom: 84 },
      xAxis: { type: 'category', data: corrData.names, axisLabel: { color: cp.legendText, fontSize: 10.5, rotate: 35 } },
      yAxis: { type: 'category', data: corrData.names, axisLabel: { color: cp.legendText, fontSize: 10.5 } },
      visualMap: { min: -1, max: 1, show: false, inRange: { color: ['#0E8A5D', cp.heatMid, '#D12F2F'] } },
      series: [{ type: 'heatmap', data: pts, label: { show: corrData.names.length <= 12, color: dark ? '#F8FAFC' : '#111827', fontSize: 9.5 } }],
    }
  }, [corrData, cp, dark])

  const impOption: echarts.EChartsOption = useMemo(() => {
    if (!activeModel) return {}
    const list = [...(activeModel.feature_importance || [])].slice(0, 12).reverse()
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      grid: { left: 130, right: 16, top: 10, bottom: 22 },
      xAxis: { type: 'value', axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      yAxis: { type: 'category', data: list.map((x: any) => x.factor_id), axisLabel: { color: cp.legendText, fontSize: 10.5 } },
      series: [{ type: 'bar', barMaxWidth: 14, data: list.map((x: any) => x.importance), itemStyle: { color: cp.primary, borderRadius: [0, 3, 3, 0] } }],
    }
  }, [activeModel, cp])

  const qOption: echarts.EChartsOption = useMemo(() => {
    if (!activeModel?.quantiles) return {}
    const colors = ['#94A3B8', '#64748B', cp.primary, cp.alpha]
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: cp.tooltipBg, borderColor: cp.tooltipBorder, textStyle: { color: cp.tooltipText, fontSize: 11.5 } },
      legend: { top: 0, left: 0, itemWidth: 10, itemHeight: 6, textStyle: { color: cp.legendText, fontSize: 10.5 } },
      grid: { left: 44, right: 14, top: 30, bottom: 24 },
      xAxis: { type: 'category', data: activeModel.quantiles.dates || [], axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, axisLine: { lineStyle: { color: cp.axisLine } } },
      yAxis: { type: 'value', scale: true, axisLabel: { color: cp.axisLabel, fontSize: 10.5 }, splitLine: { lineStyle: { color: cp.splitLine, type: 'dashed' } } },
      series: ['Q1', 'Q3', 'Q5', 'TopExcess'].map((k, idx) => ({
        name: `${k} ${fmtPct(activeModel.quantiles.ann_returns?.[k], 1, true)}`,
        type: 'line',
        showSymbol: false,
        data: activeModel.quantiles.curves?.[k] || [],
        itemStyle: { color: colors[idx] },
        lineStyle: { color: colors[idx], width: idx >= 2 ? 2.1 : 1.3 },
      })),
    }
  }, [activeModel, cp])

  const cats = ['ALL', ...Array.from(new Set(factors.map((f) => f.category)))]

  return (
    <div className="space-y-3.5">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div className="seg-group">
          <button
            onClick={() => setSubTab('ml')}
            className={`seg-item inline-flex items-center gap-1.5 ${subTab === 'ml' ? 'seg-item-active' : ''}`}
          >
            <Brain className="w-3.5 h-3.5" /> GPU AlphaNet & 多因子合成 ({models.length})
          </button>
          <button
            onClick={() => setSubTab('zoo')}
            className={`seg-item inline-flex items-center gap-1.5 ${subTab === 'zoo' ? 'seg-item-active' : ''}`}
          >
            <Layers className="w-3.5 h-3.5" /> 因子资产库 ({factors.length}) & 相关性矩阵
          </button>
        </div>
        <span className="text-[11.5px] font-mono text-sub">当前勾选 {selectedIds.length} 个特征因子</span>
      </div>

      {subTab === 'ml' ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-3.5">
          {/* Left 4 Cols: Trainer Dock */}
          <div className="panel xl:col-span-4">
            <div className="panel-header"><span>Purged Walk-Forward 训练台 (5折 + 12D Embargo)</span></div>
            <div className="panel-body space-y-3 text-xs">
              <div>
                <label className="text-[11px] text-sub block mb-1">模型名称 (可选)</label>
                <input value={modelName} onChange={(e) => setModelName(e.target.value)} placeholder="如：RTX_AlphaNet_财报红利量价" className="input-field py-1.5" />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[11px] text-sub block mb-1">模型算法</label>
                  <select value={method} onChange={(e) => setMethod(e.target.value as any)} className="input-field py-1.5">
                    <option value="triple_ensemble">三核集成 (GPU+LGB+Ridge 推荐)</option>
                    <option value="gpu_alphanet">RTX GPU AlphaNet (IC-Loss)</option>
                    <option value="lightgbm">Purged LightGBM 梯度树</option>
                    <option value="ridge">Purged Ridge 岭回归</option>
                    <option value="icir_weight">滚动 ICIR 加权</option>
                    <option value="equal_weight">等权秩复合</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-sub block mb-1">预测周期 / Epochs</label>
                  <div className="flex gap-1">
                    <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} className="input-field py-1.5 w-1/2">
                      <option value={5}>5D</option><option value={10}>10D</option><option value={20}>20D</option>
                    </select>
                    <input type="number" min={10} max={60} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="input-field py-1.5 font-mono w-1/2" />
                  </div>
                </div>
              </div>
              <label className="flex items-center gap-2 text-ink cursor-pointer">
                <input type="checkbox" checked={neutralize} onChange={(e) => setNeutralize(e.target.checked)} className="accent-[var(--accent)]" />
                训练前做行业 + 市值双中性化（强烈推荐）
              </label>

              <div className="border-t border-line pt-2.5">
                <div className="flex items-center justify-between text-[11px] text-sub mb-1.5">
                  <span>选择特征因子 ({selectedIds.length}/{factors.length})</span>
                  <div className="space-x-2">
                    <button onClick={() => setSelectedIds(factors.filter((f) => ['Fundamental', 'Liquidity', 'Valuation'].includes(f.category)).slice(0, 14).map((f) => f.id))} className="text-accent hover:underline">财报+量价精选</button>
                    <button onClick={() => setSelectedIds(factors.map((f) => f.id))} className="text-sub hover:text-ink hover:underline">全选</button>
                  </div>
                </div>
                <div className="max-h-72 overflow-y-auto border border-line rounded-[4px] divide-y divide-[var(--border-subtle)]">
                  {factors.map((f) => (
                    <label key={f.id} className="flex items-center justify-between px-2.5 py-1.5 hover:bg-[var(--bg-hover)] cursor-pointer text-[11.5px]">
                      <div className="flex items-center gap-2 min-w-0">
                        <input type="checkbox" checked={selectedIds.includes(f.id)} onChange={() => toggle(f.id)} className="accent-[var(--accent)]" />
                        <span className="truncate text-ink">{f.name}</span>
                      </div>
                      <span className={`px-1.5 rounded-[3px] text-[10px] font-mono font-bold ${gradeBadgeClass(f.metrics?.grade)}`}>{f.metrics?.grade || '—'}</span>
                    </label>
                  ))}
                </div>
              </div>

              <button onClick={trainModel} disabled={training} className="btn-primary w-full py-2">
                {method === 'gpu_alphanet' ? <Cpu className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {training ? '正在 GPU/CPU 滚动训练 5 折 OOS...' : `开始训练 (${method})`}
              </button>
            </div>
          </div>

          {/* Right 8 Cols: Saved Models + Active Diagnostics */}
          <div className="xl:col-span-8 space-y-3.5">
            <div className="panel">
              <div className="panel-header"><span>已训练 Alpha 模型仓库</span></div>
              <div className="overflow-x-auto">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>评级 / 模型名称</th>
                      <th>算法 / 设备</th>
                      <th className="text-right">全OOS IC</th>
                      <th className="text-right">ICIR(年化)</th>
                      <th className="text-right">Q5−Q1年化</th>
                      <th className="text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {models.map((m) => (
                      <tr key={m.id} onClick={() => setActiveModel(m)} className={`cursor-pointer ${activeModel?.id === m.id ? 'bg-[var(--accent-soft)]' : ''}`}>
                        <td className="max-w-[220px] truncate">
                          <span className={`px-1.5 rounded-[3px] text-[10px] font-mono font-bold mr-1.5 ${gradeBadgeClass(m.summary?.grade)}`}>{m.summary?.grade}</span>
                          <span className="text-ink font-medium" title={m.name}>{m.name}</span>
                        </td>
                        <td className="font-mono text-sub">{m.method}</td>
                        <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(m.summary?.mean_ic, cnColor)}`}>{fmtNum(m.summary?.mean_ic, 3, true)}</td>
                        <td className="text-right font-mono tabular-nums text-accent font-semibold">{fmtNum(m.summary?.ann_icir, 2)}</td>
                        <td className={`text-right font-mono tabular-nums ${pnlColor(m.summary?.q5_minus_q1_ann, cnColor)}`}>{fmtPct(m.summary?.q5_minus_q1_ann, 1, true)}</td>
                        <td className="text-right space-x-1" onClick={(e) => e.stopPropagation()}>
                          <button onClick={() => onSendToBacktest(m.id)} className="btn-primary py-0.5 px-2 text-[11px]">回测</button>
                          <button onClick={() => bindPaper(m.id)} className="btn-secondary py-0.5 px-2 text-[11px]">绑定</button>
                          <button onClick={async () => { await apiDelete(`/api/models/${m.id}`); onChanged() }} className="text-muted hover:text-[#D12F2F] p-0.5"><Trash2 className="w-3.5 h-3.5 inline" /></button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {activeModel && (
              <>
                <div className="panel">
                  <div className="panel-header"><span>逐折 Purged Walk-Forward 样本外 IC 明细 ({activeModel.name})</span></div>
                  <div className="overflow-x-auto">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>折</th>
                          <th>训练窗 (已扣除Embargo)</th>
                          <th>样本外测试窗</th>
                          <th className="text-right">OOS Mean IC</th>
                          <th className="text-right">OOS ICIR</th>
                          <th className="text-right">日IC胜率</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(activeModel.folds || []).map((f: any) => (
                          <tr key={f.fold}>
                            <td className="font-mono font-medium">{f.fold}</td>
                            <td className="font-mono text-sub">{f.train_range?.[0]} → {f.train_range?.[1]}</td>
                            <td className="font-mono text-ink">{f.test_range?.[0]} → {f.test_range?.[1]}</td>
                            <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(f.oos_mean_ic, cnColor)}`}>{fmtNum(f.oos_mean_ic, 4, true)}</td>
                            <td className={`text-right font-mono tabular-nums ${pnlColor(f.oos_icir, cnColor)}`}>{fmtNum(f.oos_icir, 3, true)}</td>
                            <td className="text-right font-mono tabular-nums text-sub">{fmtPct(f.oos_win_rate, 1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
                  <div className="panel">
                    <div className="panel-header"><span>特征梯度/权重重要性归因</span></div>
                    <div className="panel-body"><EChartBox option={impOption} height={225} /></div>
                  </div>
                  <div className="panel">
                    <div className="panel-header"><span>模型打分五分位分层净值与头部超额</span></div>
                    <div className="panel-body"><EChartBox option={qOption} height={225} /></div>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-3.5">
          <div className="panel p-3 flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex items-center gap-2 flex-wrap">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-muted absolute left-2.5 top-2" />
                <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="过滤因子..." className="input-field pl-8 py-1 w-48" />
              </div>
              <div className="seg-group flex-wrap">
                {cats.map((c) => (
                  <button
                    key={c}
                    onClick={() => setCat(c)}
                    className={`seg-item py-0.5 px-2.5 text-[11.5px] ${cat === c ? 'seg-item-active' : ''}`}
                  >
                    {c === 'ALL' ? '全部' : CATEGORY_LABELS[c] || c}
                  </button>
                ))}
              </div>
            </div>
            <button onClick={runCorr} className="btn-secondary py-1"><Grid className="w-3.5 h-3.5 text-accent" /> 相关性热力图</button>
          </div>

          {corrData && (
            <div className="panel">
              <div className="panel-header">
                <span>截面秩相关性矩阵</span>
                <button onClick={() => setCorrData(null)}><X className="w-4 h-4 text-sub" /></button>
              </div>
              <div className="panel-body"><EChartBox option={corrOption} height={Math.max(280, corrData.names.length * 32)} /></div>
            </div>
          )}

          {detailFactor && (
            <div className="panel border-[var(--accent-border)] p-3.5 space-y-2.5">
              <div className="flex justify-between items-center">
                <span className="text-xs font-semibold text-accent">单因子深度诊断</span>
                <button onClick={() => { setDetailFactor(null); onClearInspect() }} className="btn-secondary py-0.5 px-2.5 text-[11px]">收起</button>
              </div>
              <FactorTearsheet title={detailFactor.factor?.name} formula={detailFactor.factor?.formula} evaluation={detailFactor.evaluation} cnColor={cnColor} dark={dark} />
            </div>
          )}

          <div className="panel overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="w-7">选</th>
                  <th>评级 / 因子</th>
                  <th>分类</th>
                  <th>表达式</th>
                  <th className="text-right">样本内 IC</th>
                  <th className="text-right">样本外 IC</th>
                  <th className="text-right">OOS ICIR</th>
                  <th className="text-right">Q5−Q1年化</th>
                  <th className="text-right">操作</th>
                </tr>
              </thead>
              <tbody>
                {filteredFactors.map((f) => {
                  const m = f.metrics || {}
                  return (
                    <tr key={f.id}>
                      <td><input type="checkbox" checked={selectedIds.includes(f.id)} onChange={() => toggle(f.id)} className="accent-[var(--accent)]" /></td>
                      <td>
                        <span className={`px-1.5 rounded-[3px] text-[10px] font-mono font-bold mr-1.5 ${gradeBadgeClass(m.grade)}`}>{m.grade || '—'}</span>
                        <span className="text-ink font-medium">{f.name}</span>
                      </td>
                      <td className="text-sub">{CATEGORY_LABELS[f.category] || f.category}</td>
                      <td className="font-mono text-accent max-w-[230px] truncate" title={f.formula}>{f.formula}</td>
                      <td className="text-right font-mono tabular-nums text-sub">{fmtNum(m.train_ic, 4, true)}</td>
                      <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(m.oos_ic, cnColor)}`}>{fmtNum(m.oos_ic, 4, true)}</td>
                      <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(m.oos_icir, cnColor)}`}>{fmtNum(m.oos_icir, 3, true)}</td>
                      <td className={`text-right font-mono tabular-nums ${pnlColor(m.q5_minus_q1_ann, cnColor)}`}>{fmtPct(m.q5_minus_q1_ann, 1, true)}</td>
                      <td className="text-right">
                        <button onClick={() => apiGet(`/api/factors/${f.id}/evaluate`).then(setDetailFactor)} className="btn-secondary py-0.5 px-2 text-[11px]">
                          <Eye className="w-3 h-3" /> 详析
                        </button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
