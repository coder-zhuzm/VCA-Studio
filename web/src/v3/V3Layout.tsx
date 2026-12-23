import * as Dialog from '@radix-ui/react-dialog'
import {
  ArrowLeftRight,
  AudioLines,
  CheckCircle2,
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
import { subscribeV3Covers } from '../api/v3'
import { V3Switch } from './components/ui'
import { cn } from './lib/cn'
import { useV3Store } from './store/useV3Store'
import './styles/v3.css'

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
                  <Dialog.Title className="text-base font-semibold text-white">
                    本机离线能力与资源清单
                  </Dialog.Title>
                  <Dialog.Description className="mt-1 text-xs text-[#8b94ab]">
                    模型备齐后核心流程完全断网运行，不依赖登录、云端推理或付费 API。
                  </Dialog.Description>
                </div>
                <Dialog.Close className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#8b94ab] hover:bg-[#222736] hover:text-white">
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
                  checked={isOffline}
                  disabled={togglingOffline}
                  onCheckedChange={async (checked) => {
                    setTogglingOffline(true)
                    try {
                      await toggleOfflineMode(checked)
                    } finally {
                      setTogglingOffline(false)
                    }
                  }}
                />
              </div>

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
                        <span
                          className={cn(
                            'shrink-0 text-[11px] font-medium',
                            res.present ? 'text-[#34d399]' : res.required ? 'text-[#f59e0b]' : 'text-[#64748b]',
                          )}
                        >
                          {res.present ? '已就绪' : '未安装'}
                        </span>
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
