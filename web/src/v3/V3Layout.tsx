import { LyricsKeySettings } from '../components/LyricsLookup'
import * as Dialog from '@radix-ui/react-dialog'
import {
  ArrowLeftRight,
  AudioLines,
  CheckCircle2,
  Download,
  Layers,
  ListMusic,
  Settings,
  ShieldAlert,
  SlidersHorizontal,
  WifiOff,
  X,
} from 'lucide-react'
import { MotionConfig } from 'motion/react'
import React, { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { type DownloadSource, type SeparationInstall, subscribeV3Covers, v3Api } from '../api/v3'
import { V3Switch } from './components/ui'
import { cn } from './lib/cn'
import { useV3Store } from './store/useV3Store'
import './styles/v3.css'

function fileSize(bytes: number) {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MiB` : `${Math.round(bytes / 1024)} KiB`
}

function transferStatus(job: SeparationInstall) {
  if (job.pausing) return '正在暂停…'
  if (job.phase === 'probing') return '正在测速，选择下载源…'
  if (job.phase === 'verifying') return '正在校验文件…'
  const source = job.active_source || '下载源'
  if (job.phase !== 'downloading') return `正在连接 ${source}…`
  const eta = job.eta_seconds
  const remaining = eta == null ? '' : eta < 60 ? `约 ${eta} 秒` : `约 ${Math.ceil(eta / 60)} 分钟`
  return [
    source, `${job.workers} 线程`, job.speed_bps ? `${fileSize(job.speed_bps)}/s` : '测速中',
    job.size ? `${fileSize(job.received ?? 0)} / ${fileSize(job.size)}` : fileSize(job.received ?? 0),
    remaining,
  ].filter(Boolean).join(' · ')
}

export function V3Layout({ children }: { children: React.ReactNode }) {
  const location = useLocation()
  const {
    covers,
    offlineStatus,
    loadModels,
    loadCovers,
    loadOfflineStatus,
    toggleOfflineMode,
    setCoversSnapshot,
    upsertCover,
  } = useV3Store()
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [togglingOffline, setTogglingOffline] = useState(false)
  const [install, setInstall] = useState<SeparationInstall>({ state: 'idle' })
  const [source, setSource] = useState<DownloadSource>('auto')
  const [threads, setThreads] = useState(4)
  const [starting, setStarting] = useState(false)
  const [notice, setNotice] = useState('')
  const busy = starting || install.state === 'running'
  const needsModels = offlineStatus && !offlineStatus.tiers.full_song_separation?.ready

  // On reopen, reconnect to the existing job instead of starting another download.
  useEffect(() => {
    if (!settingsOpen || starting) return
    let stale = false
    let timer: number | undefined
    const poll = async () => {
      try {
        const status = await v3Api.separationInstall()
        if (stale) return
        setInstall(status)
        if (status.state === 'running') {
          if (status.source) setSource(status.source)
          if (status.threads) setThreads(status.threads)
          timer = window.setTimeout(poll, 650)
        }
        else await loadOfflineStatus()
      } catch {
        if (!stale) timer = window.setTimeout(poll, 2500)
      }
    }
    void poll()
    return () => {
      stale = true
      window.clearTimeout(timer)
    }
  }, [settingsOpen, starting, loadOfflineStatus])

  async function installModels(id: string) {
    if (busy || offlineStatus?.offline_mode) return
    setNotice('')
    setStarting(true)
    try {
      setInstall(await v3Api.installSeparation(id, source, threads))
    } catch (err) {
      setNotice(err instanceof Error ? err.message : '启动下载失败，请重试。')
    } finally {
      setStarting(false)
    }
  }

  async function pauseInstall() {
    setStarting(true)
    setNotice('')
    try {
      setInstall(await v3Api.pauseSeparation())
    } catch (err) {
      setNotice(err instanceof Error ? err.message : '暂停失败，请重试。')
    } finally {
      setStarting(false)
    }
  }

  useEffect(() => {
    void loadModels()
    void loadCovers()
    void loadOfflineStatus()
    const unsub = subscribeV3Covers(setCoversSnapshot, upsertCover)
    return unsub
  }, [loadModels, loadCovers, loadOfflineStatus, setCoversSnapshot, upsertCover])

  const activeQueueCount = covers.filter(
    (c) => c.status === 'queued' || c.status === 'running' || c.status === 'ready_a',
  ).length

  const latestReviewCover =
    covers.find((c) => c.status === 'needs_review') ??
    covers.find((c) => c.playable_a) ??
    covers[0]
  const reviewHref = latestReviewCover ? `/review/${latestReviewCover.id}` : '/review'

  const navItems = [
    { to: '/', label: '翻唱', icon: AudioLines, active: location.pathname === '/' },
    {
      to: '/queue',
      label: '任务队列',
      icon: ListMusic,
      badge: activeQueueCount,
      active: location.pathname === '/queue',
    },
    { to: '/train', label: '声音模型', icon: Layers, active: false },
    {
      to: reviewHref,
      label: '精修台',
      icon: SlidersHorizontal,
      active: location.pathname.startsWith('/review'),
    },
  ]

  const isOffline = Boolean(offlineStatus?.offline_mode)
  const disabled = busy || isOffline || togglingOffline
  const paused = install.state === 'paused'
  const retry = paused || install.state === 'failed'
  const percent = Math.min(100, Math.round(((install.received ?? 0) / (install.size || 1)) * 100))

  return (
    <MotionConfig reducedMotion="user">
      <div className="vca-v3-root flex min-h-screen flex-col">
        {/* Top Studio Navigation Bar */}
        <header className="sticky top-0 z-30 flex h-[60px] items-center justify-between border-b border-[#1d2230] bg-[#0e1015]/92 px-6 backdrop-blur-md">
          {/* Brand */}
          <Link to="/" className="flex items-center gap-2.5 text-white no-underline">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#6370f8]/20 text-[#8691ff]">
              <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M4 6l6 12 4-8 6-4" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>
            <span className="text-[16px] font-semibold tracking-tight text-white">VCA Studio</span>
            <span className="rounded-md border border-[#2c3347] bg-[#171b26] px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-[#9ba5bd]">
              V3
            </span>
          </Link>

          {/* Center Tabs */}
          <nav className="flex h-full items-center gap-1 sm:gap-2">
            {navItems.map((item) => {
              const Icon = item.icon
              return (
                <Link
                  key={item.label}
                  to={item.to}
                  className={cn(
                    'relative flex h-full items-center gap-2 px-3.5 text-[13px] font-medium no-underline transition-colors duration-150',
                    item.active ? 'text-white' : 'text-[#8b94ab] hover:text-[#d5dce8]',
                  )}
                >
                  <Icon className="h-4 w-4" />
                  <span>{item.label}</span>
                  {typeof item.badge === 'number' && (
                    <span
                      className={cn(
                        'inline-flex h-5 min-w-5 items-center justify-center rounded-md px-1.5 text-[11px] font-semibold tabular-nums',
                        item.badge > 0 ? 'bg-[#6370f8]/25 text-[#a8b0ff]' : 'bg-[#1d2230] text-[#7a8399]',
                      )}
                    >
                      {item.badge}
                    </span>
                  )}
                  {item.active && (
                    <span className="absolute right-2 bottom-0 left-2 h-[2px] rounded-full bg-[#6370f8]" />
                  )}
                </Link>
              )
            })}
          </nav>

          {/* Right Status & V2 Switcher */}
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-transparent px-2.5 py-1.5 text-xs text-[#a5b0c7] transition-colors hover:border-[#242a3b] hover:bg-[#161a24]"
            >
              <span
                className={cn(
                  'h-2 w-2 rounded-full',
                  isOffline ? 'bg-[#f59e0b]' : 'bg-[#10b981]',
                )}
              />
              <span>{isOffline ? '断网离线模式' : '本地运行'}</span>
            </button>

            <Link
              to="/workbench"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#242a3b] bg-[#141822] px-2.5 py-1.5 text-xs text-[#9aa4bd] no-underline transition-colors hover:border-[#343d54] hover:text-white"
              title="切换至 V2 完整改词/混音/ACE工作台"
            >
              <ArrowLeftRight className="h-3.5 w-3.5" />
              <span>V2 工作台</span>
            </Link>

            <button
              type="button"
              aria-label="离线能力与系统设置"
              onClick={() => setSettingsOpen(true)}
              className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border border-transparent text-[#8b94ab] transition-colors hover:border-[#242a3b] hover:bg-[#161a24] hover:text-white"
            >
              <Settings className="h-4 w-4" />
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="mx-auto w-full max-w-[1160px] flex-1 px-6 py-8">{children}</main>

        {/* Offline Capabilities & Resource Manifest Dialog */}
        <Dialog.Root open={settingsOpen} onOpenChange={setSettingsOpen}>
          <Dialog.Portal>
            <Dialog.Overlay className="fixed inset-0 z-50 bg-black/65 backdrop-blur-xs" />
            <Dialog.Content className="vca-v3-root fixed top-1/2 left-1/2 z-50 max-h-[85vh] w-[min(640px,92vw)] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-2xl border border-[#293045] bg-[#14171f] p-6 shadow-2xl">
              <div className="flex items-start justify-between">
                <div>
                  <Dialog.Title className="m-0 text-base font-semibold text-white">
                    本机离线能力与资源清单
                  </Dialog.Title>
                  <Dialog.Description className="mt-1 text-xs text-[#8b94ab]">
                    模型备齐后核心流程完全断网运行，不依赖登录、云端推理或付费 API。
                  </Dialog.Description>
                </div>
                <Dialog.Close aria-label="关闭资源清单" className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#8b94ab] hover:bg-[#222736] hover:text-white">
                  <X className="h-4 w-4" />
                </Dialog.Close>
              </div>

              {/* Offline Mode Toggle */}
              <div className="mt-5 flex items-center justify-between rounded-xl border border-[#24293a] bg-[#10131a] px-4 py-3.5">
                <div className="flex items-center gap-3">
                  <WifiOff className="h-4 w-4 text-[#f59e0b]" />
                  <div>
                    <div className="text-sm font-medium text-white">严格离线模式</div>
                    <div className="text-xs text-[#8b94ab]">
                      禁用在线搜词、云端算力节点与隐式权重下载，仅检索本地缓存目录
                    </div>
                  </div>
                </div>
                <V3Switch
                  label="严格离线模式"
                  checked={isOffline}
                  disabled={togglingOffline}
                  onCheckedChange={async (checked) => {
                    setTogglingOffline(true)
                    try {
                      await toggleOfflineMode(checked)
                      setNotice('')
                    } catch (err) {
                      setNotice(err instanceof Error ? err.message : '切换离线模式失败')
                    } finally {
                      setTogglingOffline(false)
                    }
                  }}
                />
              </div>

              <LyricsKeySettings />

              {/* Tiered Offline Capability Summary */}
              {offlineStatus && (
                <div className="mt-4 grid grid-cols-3 gap-3">
                  {(['direct_rvc', 'full_song_separation', 'auto_refine'] as const).map((tierKey) => {
                    const tier = offlineStatus.tiers[tierKey]
                    if (!tier) return null
                    return (
                      <div
                        key={tierKey}
                        className="rounded-xl border border-[#222736] bg-[#10131a] p-3"
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-medium text-white">{tier.label}</span>
                          {tier.ready ? (
                            <CheckCircle2 className="h-4 w-4 text-[#10b981]" />
                          ) : (
                            <ShieldAlert className="h-4 w-4 text-[#f59e0b]" />
                          )}
                        </div>
                        <div className="mt-1.5 text-[11px] text-[#8b94ab]">
                          {tier.ready ? '本机权重就绪' : `缺少 ${tier.missing.length} 项必需权重`}
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}

              {(needsModels || busy || notice) && (
                <div className="mt-4 rounded-xl border border-[#303957] bg-[#171c2c] px-4 py-3">
                  <div className="flex items-center justify-between gap-3">
                    <div className="min-w-0 text-xs leading-5 text-[#aab6d3]" role="status">
                      <div className="font-medium text-white">
                        {busy ? '正在安装整曲分离资源' : paused ? '整曲分离下载已暂停' : '整曲分离模型'}
                      </div>
                      {busy ? (
                        <div className="truncate" title={install.filename}>
                          {starting ? '准备下载…' : `${install.index}/${install.total} · ${install.filename}`}
                        </div>
                      ) : isOffline ? (
                        '请先关闭严格离线模式，或导入本地资源包。'
                      ) : (
                        retry ? '继续安装将复用已保存的分片，可切换源或线程数。' :
                          '仅下载公开模型和配置，支持断点续传。干声直换可跳过。'
                      )}
                    </div>
                    <button
                      type="button"
                      disabled={busy ? starting || install.pausing : disabled}
                      onClick={() => busy ? void pauseInstall() : void installModels(retry ? install.model_id ?? 'all' : 'all')}
                      className="v3-primary-btn inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-lg px-3 py-2 text-xs"
                    >
                      {!busy && <Download className="h-3.5 w-3.5" />}
                      {busy ? (install.pausing ? '暂停中…' : '暂停') : paused ? '继续安装' : retry ? '重试安装' : '一键安装缺失项'}
                    </button>
                  </div>
                  {!busy && !isOffline && (
                    <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-[#aab6d3]">
                      <select aria-label="下载源" value={source} onChange={e => setSource(e.target.value as DownloadSource)}
                        className="rounded-lg border border-[#38415d] bg-[#10131a] px-2 py-1.5 text-white">
                        <option value="auto">自动测速</option>
                        <option value="cn">国内镜像优先</option>
                        <option value="direct">仅 GitHub 源站</option>
                      </select>
                      <select aria-label="下载线程数" value={threads} onChange={e => setThreads(Number(e.target.value))}
                        className="rounded-lg border border-[#38415d] bg-[#10131a] px-2 py-1.5 text-white">
                        {[1, 2, 4, 8].map(n => <option value={n} key={n}>{n} 线程</option>)}
                      </select>
                      <span className="text-[11px]">{source === 'direct' ? '不使用第三方镜像' : '含第三方镜像 HF-Mirror / GH-Proxy'}</span>
                    </div>
                  )}
                  {busy && (
                    <div className="mt-2 flex justify-between gap-2 text-[11px] text-[#bdc9ec] tabular-nums">
                      <span>{transferStatus(install)}{install.resumed ? ` · 续传自 ${fileSize(install.resumed)}` : ''}</span>
                      {Boolean(install.size) && <span>{percent}%</span>}
                    </div>
                  )}
                  {busy && (
                    <progress
                      aria-label="当前模型文件下载进度"
                      className="mt-2 block h-1.5 w-full accent-[#818cf8]"
                      value={install.size ? percent : undefined}
                      max={100}
                    />
                  )}
                  {(notice || (!busy && install.error)) && (
                    <div role="alert" className="mt-2 text-xs break-all text-[#fda4af]">
                      {notice || install.error}
                    </div>
                  )}
                </div>
              )}

              {/* Detailed Resource & License List */}
              {offlineStatus && (
                <div className="mt-5">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-xs font-medium text-[#cbd5e1]">权重检查与开源许可</span>
                    <span className="truncate text-[11px] text-[#64748b]">
                      {offlineStatus.models_cache_dir}
                    </span>
                  </div>
                  <div className="space-y-2">
                    {offlineStatus.resources.map((res) => (
                      <div
                        key={res.id}
                        className="flex items-start justify-between gap-3 rounded-xl border border-[#1f2433] bg-[#10131a] px-3.5 py-2.5"
                      >
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-medium text-white">{res.name}</span>
                            <span
                              className={cn(
                                'rounded px-1.5 py-0.5 text-[10px] font-medium',
                                res.commercial_ok
                                  ? 'bg-[#1c2233] text-[#94a3b8]'
                                  : 'bg-[#f59e0b]/15 text-[#fbbf24]',
                              )}
                            >
                              {res.license}
                            </span>
                            {!res.required && (
                              <span className="rounded bg-[#1a1f2c] px-1.5 py-0.5 text-[10px] text-[#64748b]">
                                可选
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 text-[11px] text-[#7c859c]">{res.note}</div>
                        </div>
                        {res.tier === 'full_song_separation' && !res.present && !isOffline ? (
                          <button
                            type="button"
                            disabled={disabled}
                            aria-label={`安装${res.name}`}
                            className="v3-ghost-btn shrink-0 cursor-pointer rounded-lg px-3 py-1.5 text-xs"
                            onClick={() => void installModels(res.id)}
                          >
                            安装
                          </button>
                        ) : (
                          <span
                            className={cn(
                              'shrink-0 text-[11px] font-medium',
                              res.present ? 'text-[#34d399]' : res.required ? 'text-[#f59e0b]' : 'text-[#64748b]',
                            )}
                          >
                            {res.present ? '已就绪' : '未安装'}
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
      </div>
    </MotionConfig>
  )
}
