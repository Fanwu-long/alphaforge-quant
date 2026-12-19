import React, { useEffect, useState } from 'react'
import { Activity, Clock, Download, Play, Radar, RefreshCw, RotateCcw, Save, Send, ShieldCheck } from 'lucide-react'
import { apiGet, apiPost, fmtMoney, fmtNum, fmtPct, pnlColor } from '../api'

interface Props {
  models: any[]
  cnColor: boolean
  onInspectStock: (code: string) => void
  onChanged: () => void
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}

export const PaperSchedulerView: React.FC<Props> = ({ models, cnColor, onInspectStock, onChanged, onToast }) => {
  const [paper, setPaper] = useState<any>(null)
  const [sched, setSched] = useState<any>(null)
  const [doctor, setDoctor] = useState<any>(null)
  const [sysLogs, setSysLogs] = useState<any[]>([])
  const [radar, setRadar] = useState<any>(null)
  const [scanningRadar, setScanningRadar] = useState(false)
  const [orderCode, setOrderCode] = useState('600519')
  const [orderSide, setOrderSide] = useState<'BUY' | 'SELL'>('BUY')
  const [orderShares, setOrderShares] = useState(100)
  const [riskCheck, setRiskCheck] = useState<any>(null)
  const [rebalPreview, setRebalPreview] = useState<any>(null)
  const [busy, setBusy] = useState(false)

  const loadAll = async () => {
    try {
      const [p, s, d, lg, rr] = await Promise.all([
        apiGet('/api/paper/state'),
        apiGet('/api/scheduler/config'),
        apiGet('/api/system/doctor'),
        apiGet('/api/system/logs?limit=50'),
        apiGet('/api/risk-radar/scan?live_news=false'),
      ])
      setPaper(p.paper)
      setSched(s.scheduler)
      setDoctor(d.doctor)
      setSysLogs(lg.logs || [])
      setRadar(rr.radar || null)
    } catch {
      // ignore
    }
  }

  useEffect(() => { loadAll() }, [])

  const runLiveRadarScan = async () => {
    setScanningRadar(true)
    try {
      const rr = await apiGet('/api/risk-radar/scan?live_news=true')
      setRadar(rr.radar)
      const s = rr.radar?.summary || {}
      onToast(`持仓黑天鹅雷达扫描完成: RED ${s.red || 0} / AMBER ${s.amber || 0} / GREEN ${s.green || 0}`, s.red > 0 ? 'err' : 'ok')
    } catch (e: any) {
      onToast(`雷达扫描失败: ${e.message}`, 'err')
    } finally {
      setScanningRadar(false)
    }
  }

  const runPrecheck = async () => {
    try {
      const r = await apiPost('/api/paper/precheck', { code: orderCode, side: orderSide, shares: orderShares })
      setRiskCheck(r.check)
    } catch (e: any) {
      onToast(e.message, 'err')
    }
  }

  const submitManualOrder = async () => {
    setBusy(true)
    try {
      const r = await apiPost('/api/paper/order', { code: orderCode, side: orderSide, shares: orderShares })
      setPaper(r.paper)
      setRiskCheck({ approved: true, checks: r.order.risk_checks || [] })
      onToast(`风控通过并成交: ${r.order.side} ${r.order.code} ${r.order.shares}股 @ ¥${r.order.price}`, 'ok')
      loadAll()
      onChanged()
    } catch (e: any) {
      onToast(e.message, 'err')
      runPrecheck()
    } finally {
      setBusy(false)
    }
  }

  const runRebalance = async (dryRun: boolean) => {
    setBusy(true)
    try {
      const r = await apiPost('/api/paper/rebalance', { dry_run: dryRun })
      setPaper(r.paper)
      setRebalPreview(r.rebalance)
      onToast(
        dryRun
          ? `调仓预览: 卖 ${r.rebalance.planned_sells.length} 笔 / 买 ${r.rebalance.planned_buys.length} 笔`
          : `自动调仓执行完成: 成交 ${r.rebalance.executed.length} 笔`,
        'ok'
      )
      loadAll()
      onChanged()
    } catch (e: any) {
      onToast(`调仓失败: ${e.message}`, 'err')
    } finally {
      setBusy(false)
    }
  }

  const updatePaperSettings = async (patch: any) => {
    try {
      await apiPost('/api/paper/settings', patch)
      await loadAll()
      onToast('模拟盘策略参数已更新', 'ok')
    } catch (e: any) {
      onToast(e.message, 'err')
    }
  }

  const saveSched = async () => {
    try {
      const r = await apiPost('/api/scheduler/config', sched)
      setSched(r.scheduler)
      onToast('每日盘后与周末自动挖掘定时配置已保存', 'ok')
      onChanged()
    } catch (e: any) {
      onToast(e.message, 'err')
    }
  }

  const runPipelineNow = async (syncData: boolean) => {
    try {
      await apiPost(`/api/scheduler/run-now?sync_data=${syncData}`, {})
      onToast(syncData ? '完整盘后流水线（含全池行情同步）已触发' : '盘后估值与自动调仓已触发', 'ok')
      window.setTimeout(() => { loadAll(); onChanged() }, 2500)
    } catch (e: any) {
      onToast(e.message, 'err')
    }
  }

  const resetAccount = async () => {
    if (!window.confirm('确认清空模拟盘持仓与成交记录，重置初始资金 ¥200,000？')) return
    const r = await apiPost('/api/paper/reset', { initial_cash: 200000, active_model_id: paper?.account?.active_model_id || '', top_k: 12 })
    setPaper(r.paper)
    onToast('模拟盘账户已重置', 'ok')
    onChanged()
  }

  if (!paper || !sched) {
    return (
      <div className="space-y-3.5" aria-busy="true">
        <div className="ribbon-strip grid grid-cols-2 md:grid-cols-5 divide-x divide-[var(--border-hairline)]">
          {Array.from({ length: 5 }).map((_, i) => (
            <div key={i} className="ribbon-cell space-y-2">
              <div className="skeleton h-3 w-20" />
              <div className="skeleton h-5 w-28" />
            </div>
          ))}
        </div>
        <div className="panel p-4"><div className="skeleton h-[260px] w-full" /></div>
      </div>
    )
  }

  return (
    <div className="space-y-3.5">
      {/* Unified Hairline Executive Ribbon */}
      <section className="ribbon-strip grid grid-cols-2 md:grid-cols-5 divide-y md:divide-y-0 md:divide-x divide-[var(--border-hairline)]">
        <div className="ribbon-cell">
          <div className="text-[11.5px] text-sub">模拟盘总资产 (SQLite)</div>
          <div className="text-[17px] font-semibold font-mono tabular-nums text-ink mt-0.5">{fmtMoney(paper.equity)}</div>
        </div>
        <div className="ribbon-cell">
          <div className="text-[11.5px] text-sub">累计盈亏 / 收益率</div>
          <div className={`text-[17px] font-semibold font-mono tabular-nums mt-0.5 ${pnlColor(paper.total_pnl, cnColor)}`}>
            {fmtMoney(paper.total_pnl)} ({fmtPct(paper.total_return, 2, true)})
          </div>
        </div>
        <div className="ribbon-cell">
          <div className="text-[11.5px] text-sub">可用现金 / 仓位</div>
          <div className="text-[17px] font-semibold font-mono tabular-nums text-ink mt-0.5">
            {fmtMoney(paper.cash)} <span className="text-[12.5px] text-accent">({fmtPct(paper.gross_exposure, 1)})</span>
          </div>
        </div>
        <div className="ribbon-cell">
          <div className="text-[11.5px] text-sub">数据健康体检 (Doctor)</div>
          <div className="text-[17px] font-semibold font-mono tabular-nums mt-0.5 text-[#0E8A5D]">
            {doctor?.health_score ?? '—'}/100 <span className="text-[11.5px] text-muted">{doctor?.universe?.disk_mb || 0}MB</span>
          </div>
        </div>
        <div className="ribbon-cell">
          <div className="text-[11.5px] text-sub">定时交易与周末挖掘</div>
          <div className="text-[17px] font-semibold font-mono tabular-nums mt-0.5 text-[#0E8A5D]">
            {sched.enabled ? `${sched.run_time} · ${sched.weekly_auto_mine ? '自动挖掘' : '盘后调仓'}` : '已暂停'}
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3.5">
        {/* Left 7 Cols: Binding, Positions, Order Ledger */}
        <div className="xl:col-span-7 space-y-3.5">
          <div className="panel">
            <div className="panel-header">
              <span>策略驱动与实盘报单导出 (支持 QMT / PTrade CSV)</span>
              <div className="flex items-center gap-2">
                <a href="/api/paper/export-orders?fmt=qmt" className="btn-secondary py-1 px-2.5 text-[11px]">
                  <Download className="w-3.5 h-3.5 text-accent" /> 导出 QMT 报单 CSV
                </a>
                <button onClick={resetAccount} className="text-[11px] text-sub hover:text-[#D12F2F] inline-flex items-center gap-1">
                  <RotateCcw className="w-3 h-3" /> 重置
                </button>
              </div>
            </div>
            <div className="panel-body flex flex-wrap items-end gap-2.5 text-xs">
              <div className="flex-1 min-w-[200px]">
                <label className="text-[11px] text-sub block mb-1">绑定主策略模型</label>
                <select value={paper.account.active_model_id || ''} onChange={(e) => updatePaperSettings({ active_model_id: e.target.value })} className="input-field py-1.5">
                  <option value="">-- 请选择已训练模型 --</option>
                  {models.map((m) => <option key={m.id} value={m.id}>{m.name} (ICIR {fmtNum(m.summary?.ann_icir, 2)})</option>)}
                </select>
              </div>
              <div className="w-16">
                <label className="text-[11px] text-sub block mb-1">持股数</label>
                <input type="number" value={paper.account.top_k} onChange={(e) => updatePaperSettings({ top_k: Number(e.target.value) })} className="input-field py-1.5 font-mono" />
              </div>
              <button onClick={() => runRebalance(true)} disabled={busy} className="btn-secondary py-1.5">预览调仓单</button>
              <button onClick={() => runRebalance(false)} disabled={busy} className="btn-primary py-1.5"><Send className="w-3.5 h-3.5" /> 一键调仓</button>
            </div>

            {rebalPreview && (
              <div className="px-3.5 pb-3.5">
                <div className="bg-recessed border border-line rounded-[4px] p-2.5 text-[11.5px] font-mono space-y-1">
                  <div className="text-accent font-semibold">
                    [{rebalPreview.dry_run ? '预览模式' : '已执行'}] 信号日 {rebalPreview.score_date} · 卖 {rebalPreview.planned_sells.length} / 买 {rebalPreview.planned_buys.length}
                  </div>
                  {[...rebalPreview.planned_sells, ...rebalPreview.planned_buys].map((o: any, i: number) => (
                    <div key={i} className="text-ink">{o.side} {o.code} {o.name} × {o.shares}股 — <span className="text-sub">{o.reason}</span></div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header"><span>模拟盘实时持仓 ({paper.positions.length} 只 · 严格 A 股 T+1)</span></div>
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>代码 / 简称</th>
                    <th>行业</th>
                    <th className="text-right">总股/可卖</th>
                    <th className="text-right">成本/现价</th>
                    <th className="text-right">市值/权重</th>
                    <th className="text-right">浮盈</th>
                  </tr>
                </thead>
                <tbody>
                  {paper.positions.length === 0 ? (
                    <tr><td colSpan={6} className="py-6 text-center text-muted">当前空仓</td></tr>
                  ) : (
                    paper.positions.map((p: any) => (
                      <tr key={p.code}>
                        <td>
                          <button onClick={() => onInspectStock(p.code)} className="font-mono text-accent font-medium hover:underline mr-1.5">{p.code}</button>
                          <span className="text-ink">{p.name}</span>
                        </td>
                        <td className="text-sub">{p.industry}</td>
                        <td className="text-right font-mono tabular-nums">{p.shares}/<span className="text-accent font-medium">{p.sellable_shares}</span></td>
                        <td className="text-right font-mono tabular-nums">{fmtNum(p.avg_cost, 2)}/{fmtNum(p.last_price, 2)}</td>
                        <td className="text-right font-mono tabular-nums">{fmtMoney(p.market_value)} ({fmtPct(p.weight, 1)})</td>
                        <td className={`text-right font-mono tabular-nums font-semibold ${pnlColor(p.unrealized_pnl, cnColor)}`}>
                          {fmtPct(p.unrealized_pnl_pct, 2, true)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          <div className="panel">
            <div className="panel-header"><span>模拟盘成交流水 ({paper.orders.length})</span></div>
            <div className="overflow-x-auto max-h-52 overflow-y-auto">
              <table className="data-table">
                <thead className="sticky top-0">
                  <tr>
                    <th>时间</th><th>标的</th><th>方向</th><th className="text-right">股数</th><th className="text-right">成交价</th><th className="text-right">税费</th><th>原因</th>
                  </tr>
                </thead>
                <tbody>
                  {paper.orders.map((o: any) => (
                    <tr key={o.id}>
                      <td className="font-mono text-sub">{o.created_at}</td>
                      <td><span className="font-mono text-accent font-medium mr-1">{o.code}</span>{o.name}</td>
                      <td className="font-mono font-bold">{o.side} <span className="text-[10.5px] font-normal text-muted">{o.source}</span></td>
                      <td className="text-right font-mono tabular-nums">{o.shares}</td>
                      <td className="text-right font-mono tabular-nums">{fmtNum(o.price, 2)}</td>
                      <td className="text-right font-mono tabular-nums text-sub">{fmtNum(o.fee, 1)}</td>
                      <td className="text-sub">{o.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Right 5 Cols: Risk Radar + Pre-Trade Risk Guard + Scheduler + System Logs */}
        <div className="xl:col-span-5 space-y-3.5">
          {/* Holdings Event & Black-Swan Risk Radar */}
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5">
                <Radar className="w-4 h-4 text-accent" />
                持仓黑天鹅与事件预警雷达
              </span>
              <button onClick={runLiveRadarScan} disabled={scanningRadar} className="btn-primary py-1 px-2.5 text-[11px]">
                <RefreshCw className={`w-3.5 h-3.5 ${scanningRadar ? 'animate-spin' : ''}`} />
                {scanningRadar ? '扫描实时新闻...' : '扫描实时新闻与公告'}
              </button>
            </div>
            <div className="panel-body space-y-2.5 text-[12px]">
              <div className="flex items-center justify-between font-mono text-[11px]">
                <div className="flex items-center gap-1.5">
                  <span className="px-2 py-0.5 rounded-[3px] risk-red font-semibold">RED {radar?.summary?.red ?? 0}</span>
                  <span className="px-2 py-0.5 rounded-[3px] risk-amber font-semibold">AMBER {radar?.summary?.amber ?? 0}</span>
                  <span className="px-2 py-0.5 rounded-[3px] risk-green font-semibold">GREEN {radar?.summary?.green ?? 0}</span>
                </div>
                <span className="text-muted font-sans">
                  {radar?.live_news_enabled ? '含东财实时新闻' : '离线PIT预告/风控'} · {radar?.scanned_at?.slice(11) || '—'}
                </span>
              </div>
              <div className="max-h-56 overflow-y-auto space-y-1.5">
                {(radar?.items || []).length === 0 ? (
                  <div className="text-muted font-mono text-[11px] py-4 text-center">暂无持仓标的，点击一键调仓或上方扫描查看</div>
                ) : (
                  (radar.items || []).map((it: any) => (
                    <div key={it.code} className="bg-recessed border border-line rounded-[4px] px-3 py-2 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className={`px-1.5 py-0.2 rounded-[3px] text-[10px] font-mono font-bold ${
                            it.level === 'RED' ? 'risk-red' : it.level === 'AMBER' ? 'risk-amber' : 'risk-green'
                          }`}>
                            {it.level}
                          </span>
                          <button onClick={() => onInspectStock(it.code)} className="font-mono text-accent font-medium hover:underline">
                            {it.code}
                          </button>
                          <span className="text-ink font-medium truncate">{it.name}</span>
                          <span className="text-[11px] text-muted truncate">{it.industry}</span>
                        </div>
                        {it.catalysts?.length > 0 && (
                          <span className="text-[10.5px] font-mono text-[#0E8A5D] truncate max-w-[140px]">{it.catalysts[0]}</span>
                        )}
                      </div>
                      {(it.alerts || []).map((al: any, idx: number) => (
                        <div key={idx} className={`text-[11px] font-mono ${al.level === 'RED' ? 'text-[#D12F2F]' : 'text-[#B45309]'}`}>
                          [{al.tag}] {al.detail}
                        </div>
                      ))}
                      {(it.headlines || []).slice(0, 2).map((hl: any, idx: number) => (
                        <div key={idx} className="text-[11px] text-sub truncate">
                          <span className="font-mono text-muted mr-1.5">{hl.time?.slice(5)}</span>
                          {hl.title}
                        </div>
                      ))}
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>

          {/* Pre-Trade Risk Guard */}
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5"><ShieldCheck className="w-4 h-4 text-[#0E8A5D]" /> 事前风控门禁 (Pre-Trade Risk Guard) & 手动下单</span>
            </div>
            <div className="panel-body space-y-2.5 text-xs">
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="text-[11px] text-sub block mb-1">股票代码</label>
                  <input value={orderCode} onChange={(e) => setOrderCode(e.target.value)} className="input-field py-1 font-mono" />
                </div>
                <div>
                  <label className="text-[11px] text-sub block mb-1">买卖方向</label>
                  <select value={orderSide} onChange={(e) => setOrderSide(e.target.value as any)} className="input-field py-1">
                    <option value="BUY">BUY 买入</option>
                    <option value="SELL">SELL 卖出</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-sub block mb-1">委托股数</label>
                  <input type="number" step={100} min={100} value={orderShares} onChange={(e) => setOrderShares(Number(e.target.value))} className="input-field py-1 font-mono" />
                </div>
              </div>
              <div className="flex gap-2">
                <button onClick={runPrecheck} className="btn-secondary flex-1 py-1.5">事前风控预检</button>
                <button onClick={submitManualOrder} disabled={busy} className="btn-primary flex-1 py-1.5">通过风控并成交</button>
              </div>
              {riskCheck && (
                <div className="bg-recessed border border-line rounded-[4px] p-2.5 space-y-1 text-[11px] font-mono">
                  <div className={riskCheck.approved ? 'text-[#0E8A5D] font-bold' : 'text-[#D12F2F] font-bold'}>
                    {riskCheck.approved ? 'PASS · 全部事前合规规则通过' : 'REJECT · 触发事前风控拦截'}
                  </div>
                  {(riskCheck.checks || []).map((c: any, i: number) => (
                    <div key={i} className="flex justify-between gap-2">
                      <span className={c.passed ? 'text-[#0E8A5D]' : 'text-[#D12F2F]'}>[{c.passed ? 'OK' : 'FAIL'}] {c.rule}</span>
                      <span className="text-sub truncate">{c.detail}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Daily & Weekly Cron Scheduler */}
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5"><Clock className="w-4 h-4 text-accent" /> 每日盘后全池同步 & 周末自动挖掘调度</span>
              <span className="font-mono text-[11px] text-muted">上次: {sched.last_run_date || '—'}</span>
            </div>
            <div className="panel-body space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <label className="flex items-center gap-2 text-ink cursor-pointer">
                  <input type="checkbox" checked={sched.enabled} onChange={(e) => setSched({ ...sched, enabled: e.target.checked })} className="accent-[var(--accent)]" />
                  启用每日自动定时调度
                </label>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-sub">时间</span>
                  <input type="time" value={sched.run_time} onChange={(e) => setSched({ ...sched, run_time: e.target.value })} className="input-field py-1 font-mono" />
                </div>
              </div>
              <div className="flex flex-wrap gap-3 text-[11.5px]">
                <label className="flex items-center gap-1.5 text-ink cursor-pointer">
                  <input type="checkbox" checked={sched.sync_data} onChange={(e) => setSched({ ...sched, sync_data: e.target.checked })} className="accent-[var(--accent)]" />
                  盘后全池同步行情
                </label>
                <label className="flex items-center gap-1.5 text-ink cursor-pointer">
                  <input type="checkbox" checked={sched.auto_rebalance} onChange={(e) => setSched({ ...sched, auto_rebalance: e.target.checked })} className="accent-[var(--accent)]" />
                  自动模拟调仓
                </label>
                <label className="flex items-center gap-1.5 text-ink cursor-pointer">
                  <input type="checkbox" checked={!!sched.weekly_auto_mine} onChange={(e) => setSched({ ...sched, weekly_auto_mine: e.target.checked })} className="accent-[var(--accent)]" />
                  周六自动GPU挖掘
                </label>
              </div>
              <input value={sched.webhook_url || ''} onChange={(e) => setSched({ ...sched, webhook_url: e.target.value })} placeholder="飞书/企微/钉钉 Webhook URL (可选)" className="input-field py-1 font-mono" />
              <div className="flex flex-wrap gap-1.5">
                <button onClick={saveSched} className="btn-primary py-1.5"><Save className="w-3.5 h-3.5" /> 保存</button>
                <button onClick={() => runPipelineNow(false)} className="btn-secondary py-1.5"><Play className="w-3.5 h-3.5" /> 立即估值调仓</button>
                <button onClick={() => runPipelineNow(true)} className="btn-secondary py-1.5"><RefreshCw className="w-3.5 h-3.5" /> 含全池同步</button>
              </div>
              <div className="bg-recessed border border-line rounded-[4px] px-2.5 py-1.5 text-[11px] font-mono text-sub">
                计划任务脚本: <span className="text-ink select-all">scripts\run_daily_pipeline.bat</span> · CLI: <span className="text-ink">python cli.py auto-research</span>
              </div>
            </div>
          </div>

          {/* System Doctor & Logs */}
          <div className="panel">
            <div className="panel-header">
              <span className="inline-flex items-center gap-1.5"><Activity className="w-4 h-4 text-accent" /> 工程体检与实时运行日志</span>
              <span className="font-mono text-[11px] text-[#0E8A5D] font-semibold">Health {doctor?.health_score ?? '—'}/100</span>
            </div>
            <div className="panel-body space-y-2">
              {(doctor?.issues || []).map((iss: any, i: number) => (
                <div key={i} className="text-[11px] font-mono px-2.5 py-1.5 rounded-[4px] bg-recessed border border-line text-ink">
                  <span className={iss.severity === 'WARN' ? 'text-[#B45309] font-semibold mr-1.5' : 'text-accent font-semibold mr-1.5'}>[{iss.severity}]</span>
                  {iss.detail}
                </div>
              ))}
              <div className="bg-recessed border border-line rounded-[4px] p-2.5 max-h-40 overflow-y-auto font-mono text-[10.5px] space-y-1">
                {sysLogs.length === 0 ? (
                  <div className="text-muted">暂无运行日志</div>
                ) : (
                  sysLogs.slice(0, 25).map((l, i) => (
                    <div key={i} className="text-sub break-all">
                      <span className="text-muted mr-1.5">{l.ts.slice(11)}</span>
                      <span className={l.level === 'WARNING' || l.level === 'ERROR' ? 'text-[#B45309] font-semibold mr-1' : 'text-accent mr-1'}>[{l.level}]</span>
                      <span className="text-ink">{l.msg}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
