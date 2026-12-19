export async function apiGet<T = any>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `HTTP ${res.status}`)
  }
  return res.json()
}

export async function apiPost<T = any>(url: string, body: any): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `HTTP ${res.status}`)
  }
  return res.json()
}

export async function apiDelete<T = any>(url: string): Promise<T> {
  const res = await fetch(url, { method: 'DELETE' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `HTTP ${res.status}`)
  }
  return res.json()
}

export function fmtPct(v: number | null | undefined, digits = 2, signed = false): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  const val = (v * 100).toFixed(digits)
  return `${signed && v > 0 ? '+' : ''}${val}%`
}

export function fmtNum(v: number | null | undefined, digits = 3, signed = false): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  const val = v.toFixed(digits)
  return `${signed && v > 0 ? '+' : ''}${val}`
}

export function fmtMoney(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  return '¥' + v.toLocaleString('zh-CN', { maximumFractionDigits: 0 })
}

/** Authentic A-share red-up / green-down semantic colors calibrated for crisp legibility */
export function pnlColor(val: number | null | undefined, cnColor: boolean): string {
  if (val === null || val === undefined || !Number.isFinite(val) || Math.abs(val) < 1e-9) {
    return 'text-sub'
  }
  if (cnColor) {
    return val > 0 ? 'text-[#D12F2F] dark:text-[#E05858]' : 'text-[#0E8A5D] dark:text-[#38B581]'
  }
  return val > 0 ? 'text-[#0E8A5D] dark:text-[#38B581]' : 'text-[#D12F2F] dark:text-[#E05858]'
}

export function pnlHex(val: number, cnColor: boolean): string {
  if (cnColor) return val >= 0 ? '#D12F2F' : '#0E8A5D'
  return val >= 0 ? '#0E8A5D' : '#D12F2F'
}

export function gradeBadgeClass(grade?: string): string {
  switch (grade) {
    case 'A':
      return 'badge-grade-a'
    case 'B':
      return 'badge-grade-b'
    case 'C':
      return 'badge-grade-c'
    default:
      return 'badge-grade-r'
  }
}

export interface ChartPalette {
  tooltipBg: string
  tooltipBorder: string
  tooltipText: string
  axisLabel: string
  axisLine: string
  splitLine: string
  legendText: string
  primary: string
  primaryAreaTop: string
  primaryAreaBot: string
  alpha: string
  benchmark: string
  baseline: string
  drawdown: string
  drawdownArea: string
  heatMid: string
}

export function getChartPalette(dark: boolean): ChartPalette {
  if (dark) {
    return {
      tooltipBg: '#171B22',
      tooltipBorder: '#2D3646',
      tooltipText: '#E8EDF5',
      axisLabel: '#8C98AB',
      axisLine: '#272E3B',
      splitLine: '#1F2530',
      legendText: '#98A4B8',
      primary: '#4B89DC',
      primaryAreaTop: 'rgba(75, 137, 220, 0.18)',
      primaryAreaBot: 'rgba(75, 137, 220, 0.00)',
      alpha: '#2DB5A6',
      benchmark: '#6E7B8F',
      baseline: '#94A3B8',
      drawdown: '#E05858',
      drawdownArea: 'rgba(224, 88, 88, 0.18)',
      heatMid: '#1C212A',
    }
  }
  return {
    tooltipBg: '#FFFFFF',
    tooltipBorder: '#D6DEE9',
    tooltipText: '#111827',
    axisLabel: '#64748B',
    axisLine: '#DCE3EE',
    splitLine: '#EDF1F6',
    legendText: '#526075',
    primary: '#1B4F9C',
    primaryAreaTop: 'rgba(27, 79, 156, 0.12)',
    primaryAreaBot: 'rgba(27, 79, 156, 0.00)',
    alpha: '#0F766E',
    benchmark: '#94A3B8',
    baseline: '#64748B',
    drawdown: '#D12F2F',
    drawdownArea: 'rgba(209, 47, 47, 0.11)',
    heatMid: '#F1F5F9',
  }
}

export const CATEGORY_LABELS: Record<string, string> = {
  Fundamental: '财报基本面',
  Valuation: '估值与红利',
  Event: '事件驱动',
  Liquidity: '量价换手',
  Momentum: '动量趋势',
  Reversal: '反转微观',
  Volatility: '波动风控',
  Mined: 'GPU挖掘',
  Custom: '自定义',
}
