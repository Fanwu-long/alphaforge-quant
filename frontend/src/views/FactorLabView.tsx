import React, { useEffect, useRef, useState } from 'react'
import { Award, BookmarkPlus, Cpu, Play, Repeat, Terminal } from 'lucide-react'
import { apiGet, apiPost, fmtNum, fmtPct, gradeBadgeClass, pnlColor } from '../api'
import { FactorTearsheet } from '../components/FactorTearsheet'

interface Props {
  dslRef: { fields: any[]; operators: any[] } | null
  gpu: any
  cnColor: boolean
  dark?: boolean
  onFactorSaved: () => void
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}

const PRESETS = [
  { name: 'PB-ROE 质量价值', formula: '0.5 * cs_rank(bp_pit) + 0.5 * cs_rank(roe_pit)' },
  { name: '红利低波质量复合', formula: '0.4 * cs_rank(div_yield_pit) + 0.35 * cs_rank(roe_pit) + 0.25 * cs_rank(-ts_std(ret1, 20))' },
  { name: '现金流+低换手防御', formula: '0.5 * cs_rank(ocf_yield_pit) + 0.5 * cs_rank(-ts_mean(turnover, 20))' },
  { name: '隔夜减日内剪刀差', formula: 'ts_mean((open / ts_delay(close, 1) - 1.0) - (close / open - 1.0), 20)' },
  { name: 'GARP 估值成长共振', formula: '0.4 * cs_rank(ep_pit) + 0.3 * cs_rank(profit_yoy_pit) + 0.3 * cs_rank(ocf_yield_pit)' },
]

export const FactorLabView: React.FC<Props> = ({ dslRef, gpu, cnColor, dark = false, onFactorSaved, onToast }) => {
  const [subTab, setSubTab] = useState<'auto_pipeline' | 'gpu_miner' | 'dsl'>('auto_pipeline')
  const [autoStatus, setAutoStatus] = useState<any>(null)
  const [autoCandidates, setAutoCandidates] = useState(320)
  const [autoRetrain, setAutoRetrain] = useState(true)
  const [autoBind, setAutoBind] = useState(false)
  const [autoJob, setAutoJob] = useState<any>(null)

  const [formula, setFormula] = useState(PRESETS[0].formula)
  const [horizon, setHorizon] = useState(10)
  const [neutralize, setNeutralize] = useState(true)
  const [labelMode, setLabelMode] = useState<'open' | 'close'>('open')
  const [evalLoading, setEvalLoading] = useState(false)
  const [evalRes, setEvalRes] = useState<any>(null)
  const [saveName, setSaveName] = useState('')
  const [saveCat, setSaveCat] = useState('Fundamental')

  const [mineMode, setMineMode] = useState<'gpu_cuda' | 'hybrid' | 'gp' | 'template'>(gpu?.available ? 'gpu_cuda' : 'hybrid')
  const [nCandidates, setNCandidates] = useState(360)
  const [minTrainIcir, setMinTrainIcir] = useState(0.08)
  const [maxCorr, setMaxCorr] = useState(0.68)
  const [topN, setTopN] = useState(12)
  const [seed, setSeed] = useState(42)
  const [job, setJob] = useState<any>(null)
  const [mineRes, setMineRes] = useState<any>(null)
  const pollRef = useRef<number | null>(null)

  const loadAutoStatus = async () => {
    try {
      const r = await apiGet('/api/auto-research/status')
      setAutoStatus(r)
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    loadAutoStatus()
    return () => { if (pollRef.current) window.clearInterval(pollRef.current) }
  }, [])

  const startAutoCycle = async () => {
    try {
      const { job: j } = await apiPost('/api/auto-research/run', {
        n_candidates: autoCandidates,
        retrain_challenger: autoRetrain,
        auto_bind_champion: autoBind,
      })
      setAutoJob(j)
      if (pollRef.current) window.clearInterval(pollRef.current)
      pollRef.current = window.setInterval(async () => {
        try {
          const r = await apiGet(`/api/jobs/${j.id}`)
          setAutoJob(r.job)
          if (r.job.status === 'completed') {
            if (pollRef.current) window.clearInterval(pollRef.current)
            const res = r.job.result
            onToast(
              `全自动研究完成：自动入库 ${res.promoted_count} 个正交因子${res.promoted_to_champion ? '，并晋升为新冠军模型！' : ''}`,
              'ok'
            )
            loadAutoStatus()
            onFactorSaved()
          } else if (r.job.status === 'failed') {
            if (pollRef.current) window.clearInterval(pollRef.current)
            onToast(`全自动研究异常: ${r.job.error}`, 'err')
          }
        } catch {
          // ignore
        }
      }, 800)
    } catch (e: any) {
      onToast(`启动失败: ${e.message}`, 'err')
    }
  }

  const runEval = async (expr?: string) => {
    const f = (expr ?? formula).trim()
    if (!f) return
    setEvalLoading(true)
    try {
      const r = await apiPost('/api/factors/evaluate', {
        formula: f, horizon, neutralize_liq: neutralize, label_mode: labelMode,
      })
      setEvalRes(r)
    } catch (e: any) {
      onToast(`表达式错误: ${e.message}`, 'err')
    } finally {
      setEvalLoading(false)
    }
  }

  const saveCurrent = async () => {
    const nm = saveName.trim() || `Alpha_${new Date().toTimeString().slice(0, 5).replace(':', '')}`
    try {
      await apiPost('/api/factors', { name: nm, category: saveCat, formula: formula.trim(), source: 'custom' })
      onToast(`因子「${nm}」已入库`, 'ok')
      setSaveName('')
      onFactorSaved()
    } catch (e: any) {
      onToast(`入库失败: ${e.message}`, 'err')
    }
  }

  const promoteMined = async (c: any) => {
    try {
      await apiPost('/api/factors', {
        name: c.name,
        category: c.category || 'Mined',
        formula: c.formula,
        description: `GPU/自动化挖掘 (${c.origin}) | OOS IC ${fmtNum(c.oos_ic, 4, true)}, MaxCorr ${fmtNum(c.max_corr_existing, 2)}`,
        source: 'mined',
      })
      onToast(`已收录「${c.name}」至因子库`, 'ok')
      onFactorSaved()
    } catch (e: any) {
      onToast(`入库失败: ${e.message}`, 'err')
    }
  }

  const startMine = async () => {
    try {
      const { job: j } = await apiPost('/api/mining/start', {
        mode: mineMode, n_candidates: nCandidates, horizon, min_train_icir: minTrainIcir, max_corr: maxCorr, top_n: topN, seed,
      })
      setJob(j)
      setMineRes(null)
      if (pollRef.current) window.clearInterval(pollRef.current)
      pollRef.current = window.setInterval(async () => {
        try {
          const r = await apiGet(`/api/jobs/${j.id}`)
          setJob(r.job)
          if (r.job.status === 'completed') {
            setMineRes(r.job.result)
            if (pollRef.current) window.clearInterval(pollRef.current)
            onToast(`挖掘完成：评估 ${r.job.result.total_evaluated} 因子 (${r.job.result.elapsed_seconds}s)，留存 ${r.job.result.discovered_count} 个`, 'ok')
          } else if (r.job.status === 'failed') {
            if (pollRef.current) window.clearInterval(pollRef.current)
            onToast(`挖掘失败: ${r.job.error}`, 'err')
          }
        } catch {
          // ignore
        }
      }, 550)
    } catch (e: any) {
      onToast(`启动失败: ${e.message}`, 'err')
    }
  }

  const champ = autoStatus?.champion

  return (
    <div className="space-y-3.5">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="seg-group">
          <button
            onClick={() => setSubTab('auto_pipeline')}
            className={`seg-item inline-flex items-center gap-1.5 ${subTab === 'auto_pipeline' ? 'seg-item-active' : ''}`}
          >
            <Repeat className="w-3.5 h-3.5" /> 全自动挖掘与冠军迭代
          </button>
          <button
            onClick={() => setSubTab('gpu_miner')}
            className={`seg-item inline-flex items-center gap-1.5 ${subTab === 'gpu_miner' ? 'seg-item-active' : ''}`}
          >
            <Cpu className="w-3.5 h-3.5" /> GPU 批量因子挖掘机
          </button>
          <button
            onClick={() => setSubTab('dsl')}
            className={`seg-item inline-flex items-center gap-1.5 ${subTab === 'dsl' ? 'seg-item-active' : ''}`}
          >
            <Terminal className="w-3.5 h-3.5" /> Alpha DSL 表达式终端
          </button>
        </div>

        {gpu?.available && (
          <div className="text-[11.5px] font-mono text-sub">
            {gpu.name} · {gpu.vram_total_gb}GB CUDA {gpu.cuda_version}
          </div>
        )}
      </div>

      {/* TAB 1: Autonomous Research & Champion/Challenger Pipeline */}
      {subTab === 'auto_pipeline' && (
        <div className="space-y-3.5">
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5 text-accent">
                <Award className="w-4 h-4" /> 当前在役冠军模型 (Production Champion · 严格 OOS 胜出)
              </span>
              {champ && <span className="font-mono text-[11px] text-muted">晋升于 {champ.promoted_at}</span>}
            </div>
            {champ ? (
              <div className="grid grid-cols-2 md:grid-cols-6 divide-y md:divide-y-0 md:divide-x divide-[var(--border-hairline)] text-xs">
                <div className="ribbon-cell col-span-2 flex items-center gap-3">
                  <img
                    src="/assets/alpha-prism.jpg"
                    alt="Champion Model"
                    className="w-11 h-11 rounded-[5px] border border-line object-cover shrink-0"
                  />
                  <div className="min-w-0">
                    <div className="text-[11px] text-sub">冠军模型</div>
                    <div className="font-semibold text-ink text-[13.5px] mt-0.5 truncate">{champ.model_name}</div>
                    <div className="font-mono text-[10.5px] text-muted mt-0.5 truncate">{champ.model_id}</div>
                  </div>
                </div>
                <div className="ribbon-cell">
                  <div className="text-[11px] text-sub">样本外年化 / 超额</div>
                  <div className={`font-mono font-semibold text-[15px] mt-0.5 ${pnlColor(champ.metrics?.cagr, cnColor)}`}>
                    {fmtPct(champ.metrics?.cagr, 1, true)} / {fmtPct(champ.metrics?.excess_cagr, 1, true)}
                  </div>
                </div>
                <div className="ribbon-cell">
                  <div className="text-[11px] text-sub">夏普 / 最大回撤</div>
                  <div className="font-mono font-semibold text-[15px] text-ink mt-0.5">
                    {fmtNum(champ.metrics?.sharpe, 2)} / {fmtPct(champ.metrics?.max_dd, 1)}
                  </div>
                </div>
                <div className="ribbon-cell">
                  <div className="text-[11px] text-sub">OOS 年化 ICIR</div>
                  <div className="font-mono font-semibold text-[15px] text-accent mt-0.5">{fmtNum(champ.model_summary?.ann_icir, 2)}</div>
                </div>
                <div className="ribbon-cell">
                  <div className="text-[11px] text-sub">冠军综合评分</div>
                  <div className="font-mono font-semibold text-[15px] text-[#0F766E] mt-0.5">{fmtNum(champ.composite_score, 3)}</div>
                </div>
              </div>
            ) : (
              <div className="panel-body text-xs text-muted">尚未产生自动晋升冠军，点击下方启动全自动研究循环即可生成。</div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header">
              <span>4 阶段无人值守自动研究流水线：GPU 挖掘 → 三重门禁入库 → 三核挑战者训练 → 冠军 OOS 对决</span>
              <button onClick={startAutoCycle} disabled={autoJob?.status === 'running'} className="btn-primary py-1.5">
                <Play className="w-3.5 h-3.5" />
                {autoJob?.status === 'running' ? '全自动流水线运行中...' : '立即启动一轮全自动研究'}
              </button>
            </div>
            <div className="panel-body flex flex-wrap items-center gap-4 text-xs">
              <label className="flex items-center gap-2 text-ink">
                单轮 GPU 候选数
                <input type="number" step={80} min={80} max={1200} value={autoCandidates} onChange={(e) => setAutoCandidates(Number(e.target.value))} className="input-field py-1 w-24 font-mono" />
              </label>
              <label className="flex items-center gap-1.5 text-ink cursor-pointer">
                <input type="checkbox" checked={autoRetrain} onChange={(e) => setAutoRetrain(e.target.checked)} className="accent-[var(--accent)]" />
                自动训练三核挑战者 (GPU AlphaNet + LightGBM + Ridge) 并与冠军 OOS 对决
              </label>
              <label className="flex items-center gap-1.5 text-ink cursor-pointer">
                <input type="checkbox" checked={autoBind} onChange={(e) => setAutoBind(e.target.checked)} className="accent-[var(--accent)]" />
                若挑战者胜出，自动热切换至模拟盘主策略
              </label>
            </div>
            {autoJob?.status === 'running' && (
              <div className="px-3.5 pb-3.5">
                <div className="bg-[var(--accent-soft)] border border-[var(--accent-border)] rounded-[4px] px-3 py-2 text-[11.5px] font-mono text-accent">
                  {autoJob.progress?.stage || '初始化...'} — {autoJob.progress?.detail || autoJob.progress?.phase || ''}
                </div>
              </div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header"><span>历史自动化挖掘与冠军迭代审计台账 ({autoStatus?.history?.length || 0} 轮)</span></div>
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>轮次 ID / 完成时间</th>
                    <th className="text-right">GPU 评估量</th>
                    <th className="text-right">OOS 留存</th>
                    <th className="text-right">三重门禁入库</th>
                    <th>挑战者回测表现 (CAGR / Alpha / Sharpe / MaxDD)</th>
                    <th className="text-right">冠军决策</th>
                  </tr>
                </thead>
                <tbody>
                  {(autoStatus?.history || []).length === 0 ? (
                    <tr><td colSpan={6} className="py-6 text-center text-muted">尚无自动化挖掘记录</td></tr>
                  ) : (
                    (autoStatus?.history || []).map((h: any) => (
                      <tr key={h.run_id}>
                        <td>
                          <span className="font-mono text-ink font-medium mr-2">{h.run_id}</span>
                          <span className="font-mono text-[11px] text-muted">{h.finished_at} ({h.elapsed_seconds}s)</span>
                        </td>
                        <td className="text-right font-mono tabular-nums">{h.total_evaluated} ({h.throughput_fps}/s)</td>
                        <td className="text-right font-mono tabular-nums text-accent">{fmtPct(h.oos_retention_rate, 0)}</td>
                        <td className="text-right font-mono tabular-nums text-accent font-semibold">+{h.promoted_count} 因子</td>
                        <td className="font-mono tabular-nums">
                          {h.challenger ? (
                            <span>
                              <span className={pnlColor(h.challenger.cagr, cnColor)}>{fmtPct(h.challenger.cagr, 1, true)}</span>
                              {' / '}
                              <span className={pnlColor(h.challenger.excess_cagr, cnColor)}>{fmtPct(h.challenger.excess_cagr, 1, true)}</span>
                              {' / Sh '}
                              <span className="text-ink font-semibold">{fmtNum(h.challenger.sharpe, 2)}</span>
                              {' / DD '}
                              <span className="text-sub">{fmtPct(h.challenger.max_dd, 1)}</span>
                            </span>
                          ) : '未重训'}
                        </td>
                        <td className="text-right">
                          {h.promoted_to_champion ? (
                            <span className="px-2 py-0.5 rounded-[3px] text-[10.5px] font-mono risk-green font-semibold">晋升新冠军</span>
                          ) : (
                            <span className="text-[11px] font-mono text-muted">保留原冠军</span>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Interactive GPU Miner */}
      {subTab === 'gpu_miner' && (
        <div className="space-y-3.5">
          <div className="panel">
            <div className="panel-header">
              <span>GPU 交互式批量因子挖掘（训练集寻优 ≤ 2023-12-31 · 样本外验真 ≥ 2024-01-01 · 矩阵正交去重）</span>
              <button onClick={startMine} disabled={job?.status === 'running'} className="btn-primary py-1.5">
                <Play className="w-3.5 h-3.5" />
                {job?.status === 'running' ? 'GPU 计算中...' : '启动 GPU 挖掘'}
              </button>
            </div>
            <div className="panel-body grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs">
              <div>
                <label className="text-[11px] text-sub block mb-1">挖掘引擎</label>
                <select value={mineMode} onChange={(e) => setMineMode(e.target.value as any)} className="input-field py-1">
                  <option value="gpu_cuda">RTX CUDA 批量张量挖掘</option>
                  <option value="hybrid">CPU 混合 (模板 + GP树)</option>
                  <option value="gp">纯遗传规划树 (GP)</option>
                  <option value="template">经济模板网格扫描</option>
                </select>
              </div>
              <div>
                <label className="text-[11px] text-sub block mb-1">候选表达式规模</label>
                <input type="number" step={100} min={80} max={2000} value={nCandidates} onChange={(e) => setNCandidates(Number(e.target.value))} className="input-field py-1 font-mono" />
              </div>
              <div>
                <label className="text-[11px] text-sub block mb-1">预测周期</label>
                <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} className="input-field py-1">
                  <option value={5}>5D</option><option value={10}>10D</option><option value={20}>20D</option>
                </select>
              </div>
              <div>
                <label className="text-[11px] text-sub block mb-1">Train 最小 ICIR</label>
                <input type="number" step={0.01} min={0.02} max={0.3} value={minTrainIcir} onChange={(e) => setMinTrainIcir(Number(e.target.value))} className="input-field py-1 font-mono" />
              </div>
              <div>
                <label className="text-[11px] text-sub block mb-1">最大相关性去重</label>
                <input type="number" step={0.05} min={0.3} max={0.9} value={maxCorr} onChange={(e) => setMaxCorr(Number(e.target.value))} className="input-field py-1 font-mono" />
              </div>
              <div>
                <label className="text-[11px] text-sub block mb-1">保留 Top-N / Seed</label>
                <div className="flex gap-1">
                  <input type="number" min={3} max={25} value={topN} onChange={(e) => setTopN(Number(e.target.value))} className="input-field py-1 font-mono w-1/2" />
                  <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="input-field py-1 font-mono w-1/2" />
                </div>
              </div>
            </div>

            {job?.status === 'running' && (
              <div className="px-3.5 pb-3.5">
                <div className="bg-[var(--accent-soft)] border border-[var(--accent-border)] rounded-[4px] px-3 py-2 flex items-center justify-between text-[11.5px] font-mono">
                  <span className="text-accent">[{job.progress?.device || 'CUDA'}] {job.progress?.phase || 'running'} · {job.progress?.evaluated || 0}/{job.progress?.total_steps || nCandidates}</span>
                  <span className="text-sub">初筛: {job.progress?.candidates_found || 0}</span>
                </div>
              </div>
            )}
          </div>

          {mineRes && (
            <div className="panel">
              <div className="panel-header">
                <span>挖掘结果 · {mineRes.total_evaluated} 公式 ({mineRes.elapsed_seconds}s · {mineRes.throughput_factors_per_sec}/s)</span>
                <span className="font-mono text-[11.5px] text-accent">OOS 正留存: {fmtPct(mineRes.oos_retention_rate, 0)}</span>
              </div>
              <div className="overflow-x-auto">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>级/名称</th>
                      <th>挖掘公式</th>
                      <th className="text-right">TrIR</th>
                      <th className="text-right">OOS IC</th>
                      <th className="text-right">OOS IR</th>
                      <th className="text-right">Corr</th>
                      <th className="text-right">Q5-Q1</th>
                      <th className="text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(mineRes.candidates || []).map((c: any, idx: number) => (
                      <tr key={idx}>
                        <td className="max-w-[175px] truncate">
                          <span className={`px-1.5 rounded-[3px] text-[10px] font-mono font-bold mr-1.5 ${gradeBadgeClass(c.grade)}`}>{c.grade}</span>
                          <span className="text-ink" title={c.name}>{c.name}</span>
                        </td>
                        <td className="max-w-[260px] truncate font-mono text-accent" title={c.formula}>{c.formula}</td>
                        <td className="text-right font-mono tabular-nums text-sub">{fmtNum(c.train_icir, 2, true)}</td>
                        <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(c.oos_ic, cnColor)}`}>{fmtNum(c.oos_ic, 3, true)}</td>
                        <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(c.oos_icir, cnColor)}`}>{fmtNum(c.oos_icir, 2, true)}</td>
                        <td className="text-right font-mono tabular-nums text-sub">{fmtNum(c.max_corr_existing, 2)}</td>
                        <td className={`text-right font-mono tabular-nums ${pnlColor(c.q5_minus_q1_ann, cnColor)}`}>{fmtPct(c.q5_minus_q1_ann, 1, true)}</td>
                        <td className="text-right space-x-1">
                          <button onClick={() => { setFormula(c.formula); setSubTab('dsl'); runEval(c.formula) }} className="btn-secondary py-0.5 px-2 text-[11px]">诊断</button>
                          <button onClick={() => promoteMined(c)} className="btn-primary py-0.5 px-2 text-[11px]">入库</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: Alpha DSL Terminal */}
      {subTab === 'dsl' && (
        <div className="space-y-3.5">
          <div className="panel">
            <div className="panel-header">
              <span>Alpha DSL 表达式编辑器</span>
              <div className="flex flex-wrap gap-1.5">
                {PRESETS.map((p) => (
                  <button key={p.name} onClick={() => { setFormula(p.formula); runEval(p.formula) }} className="btn-secondary py-0.5 px-2 text-[11px]">
                    {p.name}
                  </button>
                ))}
              </div>
            </div>
            <div className="panel-body space-y-2.5">
              <textarea value={formula} onChange={(e) => setFormula(e.target.value)} rows={2} className="input-field font-mono text-[12.5px] text-accent p-3" />
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-1.5 text-sub">
                    周期
                    <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} className="input-field py-1 w-16">
                      <option value={1}>1D</option><option value={5}>5D</option><option value={10}>10D</option><option value={20}>20D</option>
                    </select>
                  </label>
                  <label className="flex items-center gap-1.5 text-sub">
                    标签
                    <select value={labelMode} onChange={(e) => setLabelMode(e.target.value as any)} className="input-field py-1 w-24">
                      <option value="open">T+1开盘</option><option value="close">收盘对照</option>
                    </select>
                  </label>
                  <label className="flex items-center gap-1.5 text-ink cursor-pointer">
                    <input type="checkbox" checked={neutralize} onChange={(e) => setNeutralize(e.target.checked)} className="accent-[var(--accent)]" />
                    行业+市值中性化
                  </label>
                </div>
                <div className="flex items-center gap-2">
                  <input value={saveName} onChange={(e) => setSaveName(e.target.value)} placeholder="命名入库..." className="input-field py-1 w-36 text-xs" />
                  <select value={saveCat} onChange={(e) => setSaveCat(e.target.value)} className="input-field py-1 w-28 text-xs">
                    <option value="Fundamental">财报基本面</option><option value="Valuation">估值与红利</option><option value="Event">事件驱动</option><option value="Liquidity">量价换手</option><option value="Volatility">波动</option><option value="Custom">自定义</option>
                  </select>
                  <button onClick={saveCurrent} className="btn-secondary py-1"><BookmarkPlus className="w-3.5 h-3.5" /> 入库</button>
                  <button onClick={() => runEval()} disabled={evalLoading} className="btn-primary py-1"><Play className="w-3.5 h-3.5" /> {evalLoading ? '计算中...' : '运行诊断'}</button>
                </div>
              </div>
              {dslRef && (
                <details className="pt-2 border-t border-line">
                  <summary className="text-[11.5px] text-sub cursor-pointer hover:text-ink">字段 ({dslRef.fields.length}) · 算子 ({dslRef.operators.length}) — 点击插入</summary>
                  <div className="mt-2 grid grid-cols-1 lg:grid-cols-2 gap-2.5 text-[11px]">
                    <div className="bg-recessed p-2.5 rounded-[4px] border border-line flex flex-wrap gap-1.5">
                      {dslRef.fields.map((f: any) => <button key={f.name} onClick={() => setFormula((s) => `${s} ${f.name}`)} title={f.desc} className="px-2 py-0.5 bg-surface border border-line hover:border-[var(--accent)] text-accent font-mono rounded-[3px]">{f.name}</button>)}
                    </div>
                    <div className="bg-recessed p-2.5 rounded-[4px] border border-line flex flex-wrap gap-1.5">
                      {dslRef.operators.map((op: any) => <button key={op.sig} onClick={() => setFormula((s) => `${s} ${op.sig}`)} title={op.desc} className="px-2 py-0.5 bg-surface border border-line hover:border-[var(--accent)] text-[#0F766E] font-mono rounded-[3px]">{op.sig}</button>)}
                    </div>
                  </div>
                </details>
              )}
            </div>
          </div>
          {evalRes && <FactorTearsheet formula={evalRes.formula} evaluation={evalRes.evaluation} cnColor={cnColor} dark={dark} />}
        </div>
      )}
    </div>
  )
}
