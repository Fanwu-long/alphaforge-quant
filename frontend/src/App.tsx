import React, { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  BarChart2,
  Brain,
  CandlestickChart,
  Clock,
  Cpu,
  LayoutGrid,
  Moon,
  RefreshCw,
  ShieldAlert,
  Sun,
  Trophy,
} from 'lucide-react'
import { apiGet, fmtMoney, fmtNum, fmtPct, pnlColor, pnlHex } from './api'
import { OverviewView } from './views/OverviewView'
import { MarketView } from './views/MarketView'
import { FactorLabView } from './views/FactorLabView'
import { FactorMlView } from './views/FactorMlView'
import { BacktestView } from './views/BacktestView'
import { PaperSchedulerView } from './views/PaperSchedulerView'

type TabId = 'overview' | 'market' | 'lab' | 'ml' | 'backtest' | 'paper'

const NAV_ITEMS: { id: TabId; label: string; key: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: '投研总览', key: 'F1', icon: <LayoutGrid className="w-4 h-4" /> },
  { id: 'market', label: '行情与K线', key: 'F2', icon: <CandlestickChart className="w-4 h-4" /> },
  { id: 'lab', label: 'GPU 因子挖掘', key: 'F3', icon: <Cpu className="w-4 h-4" /> },
  { id: 'ml', label: '因子库与模型', key: 'F4', icon: <Brain className="w-4 h-4" /> },
  { id: 'backtest', label: '策略回测归因', key: 'F5', icon: <BarChart2 className="w-4 h-4" /> },
  { id: 'paper', label: '模拟盘与风控', key: 'F6', icon: <Clock className="w-4 h-4" /> },
]

export default function App() {
  const [tab, setTab] = useState<TabId>('overview')
  const [dark, setDark] = useState<boolean>(() => localStorage.getItem('af_theme') === 'dark')
  const [cnColor, setCnColor] = useState(true) // Default: A-share Red-Up / Green-Down
  const [overview, setOverview] = useState<any>(null)
  const [factors, setFactors] = useState<any[]>([])
  const [models, setModels] = useState<any[]>([])
  const [runs, setRuns] = useState<any[]>([])
  const [latestBt, setLatestBt] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [inspectFactorId, setInspectFactorId] = useState<string | null>(null)
  const [inspectStockCode, setInspectStockCode] = useState<string | null>(null)
  const [preselectedModelId, setPreselectedModelId] = useState<string | null>(null)
  const [toast, setToast] = useState<{ msg: string; tone: 'ok' | 'err' } | null>(null)

  useEffect(() => {
    const mode = dark ? 'dark' : 'light'
    document.documentElement.setAttribute('data-theme', mode)
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('af_theme', mode)
  }, [dark])

  const showToast = useCallback((msg: string, tone: 'ok' | 'err' = 'ok') => {
    setToast({ msg, tone })
    window.setTimeout(() => setToast(null), 4500)
  }, [])

  const refreshAll = useCallback(async () => {
    setLoading(true)
    try {
      const [ov, fl, ml, rl] = await Promise.all([
        apiGet('/api/overview'),
        apiGet('/api/factors'),
        apiGet('/api/models'),
        apiGet('/api/backtest/runs'),
      ])
      setOverview(ov)
      setFactors(fl.factors || [])
      setModels(ml.models || [])
      setRuns(rl.runs || [])
      if (ov.latest_backtest) setLatestBt(ov.latest_backtest)
    } catch (e: any) {
      showToast(`连接后端失败: ${e.message}`, 'err')
    } finally {
      setLoading(false)
    }
  }, [showToast])

  useEffect(() => { refreshAll() }, [refreshAll])

  // F1-F6 institutional shortcut navigation
  useEffect(() => {
    const map: Record<string, TabId> = {
      F1: 'overview',
      F2: 'market',
      F3: 'lab',
      F4: 'ml',
      F5: 'backtest',
      F6: 'paper',
    }
    const onKey = (e: KeyboardEvent) => {
      const targetTab = map[e.key]
      if (targetTab) {
        e.preventDefault()
        setTab(targetTab)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const idxOrder = ['000300', '000905', '000852', '399006', '000688']
  const idxQuotes = idxOrder
    .map((k) => overview?.data?.index_quotes?.[k])
    .filter(Boolean) as any[]
  const radarSum = overview?.risk_radar?.summary || { red: 0, amber: 0, green: 0, total: 0 }
  const champSharpe = overview?.champion?.metrics?.sharpe

  return (
    <div className="min-h-[100dvh] flex flex-col bg-canvas text-ink">
      {/* Crisp 48px Institutional Masthead (Daylight Paper / Charcoal Night) */}
      <header className="h-12 px-4 border-b border-line bg-surface sticky top-0 z-30 flex items-center justify-between gap-4 select-none">
        <div className="flex items-center gap-5 overflow-x-auto min-w-0">
          <div className="flex items-center gap-2.5 shrink-0 pr-4 border-r border-line">
            <span className="w-6 h-6 rounded-[4px] bg-[var(--accent)] text-white font-mono font-bold text-[11px] flex items-center justify-center tracking-tighter">
              AF
            </span>
            <span className="font-semibold text-[15px] text-ink tracking-[-0.02em]">
              AlphaForge
            </span>
            <span className="text-[11px] font-mono text-muted">量化投研终端</span>
          </div>

          {/* Top 2 Flagship Indexes (zero clipping; all 5 shown in Overview) */}
          <div className="flex items-center gap-4 shrink-0 text-[12px] font-mono">
            {idxQuotes.slice(0, 2).map((q) => (
              <div key={q.code} className="flex items-center gap-1.5">
                <span className="text-sub font-sans text-[12px]">{q.name}</span>
                <span className="text-ink font-semibold tabular-nums">{fmtNum(q.close, 1)}</span>
                <span className={`tabular-nums text-[11.5px] font-medium ${pnlColor(q.ret1, cnColor)}`}>
                  {fmtPct(q.ret1, 2, true)}
                </span>
                {Array.isArray(q.sparkline) && q.sparkline.length > 3 && (
                  <MiniSpark data={q.sparkline} color={pnlHex(q.ret1, cnColor)} width={32} height={13} />
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Hairline-Separated Financial Telemetry Bar */}
        <div className="flex items-center gap-3 shrink-0 text-[12px] font-mono">
          {champSharpe !== undefined && (
            <button
              onClick={() => setTab('backtest')}
              className="hidden xl:flex items-center gap-1.5 text-accent font-medium hover:underline"
              title="当前 Champion 样本外组合夏普比率"
            >
              <Trophy className="w-3.5 h-3.5" />
              <span className="tabular-nums">Sharpe {fmtNum(champSharpe, 2)}</span>
            </button>
          )}
          <span className="hidden xl:inline text-[var(--border-strong)]">|</span>
          <button
            onClick={() => setTab('paper')}
            className={`hidden xl:flex items-center gap-1.5 font-sans font-medium ${
              radarSum.red > 0
                ? 'text-[#D12F2F]'
                : radarSum.amber > 0
                ? 'text-[#B45309]'
                : 'text-[#0E8A5D]'
            }`}
            title="持仓黑天鹅与事件预警雷达"
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            <span>{radarSum.red > 0 ? `预警 ${radarSum.red}` : radarSum.amber > 0 ? `关注 ${radarSum.amber}` : '风控正常'}</span>
          </button>
          {overview?.gpu?.available && (
            <>
              <span className="hidden lg:inline text-[var(--border-strong)]">|</span>
              <div className="hidden lg:flex items-center gap-1.5 text-sub">
                <Activity className="w-3.5 h-3.5 text-accent" />
                <span>RTX 5070 Ti</span>
              </div>
            </>
          )}
          {overview?.paper && (
            <>
              <span className="hidden md:inline text-[var(--border-strong)]">|</span>
              <button onClick={() => setTab('paper')} className="hidden md:flex items-center gap-1.5 hover:text-accent transition-[color] duration-150">
                <span className="text-sub font-sans">模拟盘</span>
                <span className="text-ink font-semibold tabular-nums">{fmtMoney(overview.paper.equity)}</span>
                <span className={pnlColor(overview.paper.total_return, cnColor)}>{fmtPct(overview.paper.total_return, 2, true)}</span>
              </button>
            </>
          )}
          <span className="text-[var(--border-strong)]">|</span>
          <button
            onClick={() => setCnColor((v) => !v)}
            className="text-sub hover:text-ink font-sans text-[12px] transition-[color] duration-150"
            title="切换涨跌配色习惯"
          >
            {cnColor ? '红涨绿跌' : '绿涨红跌'}
          </button>
          <button
            onClick={() => setDark((v) => !v)}
            className="text-sub hover:text-ink p-1 rounded-[4px] hover:bg-[var(--bg-hover)] transition-[background-color,color] duration-150"
            title={dark ? '切换至浅色投研模式' : '切换至深色夜盘模式'}
          >
            {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
          <a href="/docs" target="_blank" rel="noreferrer" className="text-muted hover:text-accent transition-[color] duration-150">API</a>
          <button onClick={refreshAll} className="text-sub hover:text-ink p-1 transition-[color] duration-150" title="刷新全站数据">
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-accent' : ''}`} />
          </button>
        </div>
      </header>

      <div className="flex flex-1 min-h-0">
        {/* Clean Institutional Left Navigation Rail (184px) */}
        <aside className="w-[184px] shrink-0 border-r border-line bg-surface flex flex-col sticky top-12 h-[calc(100dvh-48px)]">
          <nav className="p-2.5 space-y-1 flex-1">
            {NAV_ITEMS.map((item) => {
              const active = tab === item.id
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-[5px] text-[13px] transition-[background-color,color] duration-150 ${
                    active
                      ? 'bg-[var(--accent-soft)] text-accent font-semibold'
                      : 'text-sub hover:text-ink hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    {item.icon}
                    <span>{item.label}</span>
                  </span>
                  <span className="text-[10.5px] font-mono text-muted">{item.key}</span>
                </button>
              )
            })}
          </nav>

          <div className="p-3.5 border-t border-line text-[11.5px] font-mono text-sub space-y-1.5 bg-surface-2">
            <div className="flex justify-between">
              <span className="font-sans">核心股池</span>
              <span className="text-ink font-medium tabular-nums">{overview?.data?.n_stocks || '—'} 股</span>
            </div>
            <div className="flex justify-between">
              <span className="font-sans">PIT 财报</span>
              <span className="text-ink font-medium tabular-nums">{overview?.data?.n_financial_quarters || 0} 季</span>
            </div>
            <div className="flex justify-between">
              <span className="font-sans">事件公告</span>
              <span className="text-ink font-medium tabular-nums">{overview?.data?.n_event_files || 0} 期</span>
            </div>
            <div className="flex justify-between">
              <span className="font-sans">健康体检</span>
              <span className="text-[#0E8A5D] font-semibold tabular-nums">{overview?.doctor_score ?? '—'}/100</span>
            </div>
            <div className="flex justify-between">
              <span className="font-sans">盘后调度</span>
              <span className={overview?.scheduler?.enabled ? 'text-[#0E8A5D] font-medium' : 'text-muted'}>
                {overview?.scheduler?.enabled ? overview.scheduler.run_time : '已暂停'}
              </span>
            </div>
          </div>
        </aside>

        {/* Main Workspace Canvas */}
        <main className="flex-1 p-4 min-w-0 max-w-[1920px]">
          {tab === 'overview' && (
            <OverviewView
              overview={overview}
              cnColor={cnColor}
              dark={dark}
              onNavigate={(t) => setTab(t as TabId)}
              onInspectFactor={(fid) => { setInspectFactorId(fid); setTab('ml') }}
              onInspectStock={(code) => { setInspectStockCode(code); setTab('market') }}
            />
          )}
          {tab === 'market' && (
            <MarketView
              initialCode={inspectStockCode}
              cnColor={cnColor}
              dark={dark}
              onPaperUpdated={refreshAll}
              onToast={showToast}
            />
          )}
          {tab === 'lab' && (
            <FactorLabView
              dslRef={overview?.dsl_reference || null}
              gpu={overview?.gpu}
              cnColor={cnColor}
              dark={dark}
              onFactorSaved={refreshAll}
              onToast={showToast}
            />
          )}
          {tab === 'ml' && (
            <FactorMlView
              factors={factors}
              models={models}
              gpu={overview?.gpu}
              cnColor={cnColor}
              dark={dark}
              inspectFactorId={inspectFactorId}
              onClearInspect={() => setInspectFactorId(null)}
              onChanged={refreshAll}
              onSendToBacktest={(mid) => { setPreselectedModelId(mid); setTab('backtest') }}
              onToast={showToast}
            />
          )}
          {tab === 'backtest' && (
            <BacktestView
              factors={factors}
              models={models}
              runs={runs}
              cnColor={cnColor}
              dark={dark}
              preselectedModelId={preselectedModelId}
              initialBacktest={latestBt}
              onBacktestCompleted={(bt) => { setLatestBt(bt); refreshAll() }}
              onInspectStock={(code) => { setInspectStockCode(code); setTab('market') }}
              onToast={showToast}
            />
          )}
          {tab === 'paper' && (
            <PaperSchedulerView
              models={models}
              cnColor={cnColor}
              onInspectStock={(code) => { setInspectStockCode(code); setTab('market') }}
              onChanged={refreshAll}
              onToast={showToast}
            />
          )}
        </main>
      </div>

      {toast && (
        <div className={`fixed bottom-4 right-4 z-50 px-4 py-2.5 rounded-[5px] border text-xs font-medium shadow-lg ${
          toast.tone === 'ok' ? 'risk-green' : 'risk-red'
        }`}>
          {toast.msg}
        </div>
      )}
    </div>
  )
}

const MiniSpark: React.FC<{ data: number[]; color: string; width?: number; height?: number }> = ({
  data, color, width = 34, height = 14,
}) => {
  const min = Math.min(...data)
  const max = Math.max(...data)
  const span = max - min || 1
  const pts = data
    .map((v, i) => `${((i / (data.length - 1)) * width).toFixed(1)},${(height - 1 - ((v - min) / span) * (height - 2)).toFixed(1)}`)
    .join(' ')
  return (
    <svg width={width} height={height} className="overflow-visible shrink-0 opacity-90">
      <polyline fill="none" stroke={color} strokeWidth="1.4" points={pts} />
    </svg>
  )
}
