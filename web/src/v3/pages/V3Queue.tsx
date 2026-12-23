import {
  AlertTriangle,
  Check,
  ChevronDown,
  Download,
  History,
  Play,
  Plus,
  RotateCcw,
  Sparkles,
  XCircle,
} from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { type V3CoverRecord, v3Api } from '../../api/v3'
import {
  V3CoverArt,
  V3GhostButton,
  V3PrimaryButton,
  V3StatusBadge,
} from '../components/ui'
import { cn } from '../lib/cn'
import { useV3Store } from '../store/useV3Store'

const CANONICAL_STEPS: Array<{ key: string; index: number; label: string }> = [
  { key: 'prepare', index: 1, label: '素材准备' },
  { key: 'base_convert', index: 2, label: '基础换声' },
  { key: 'phrase_check', index: 3, label: '逐句检查' },
  { key: 'local_refine', index: 4, label: '局部修复' },
  { key: 'finalize', index: 5, label: '结果整理' },
]

export function V3Queue() {
  const navigate = useNavigate()
  const { covers, upsertCover } = useV3Store()
  const [logsExpanded, setLogsExpanded] = useState(false)
  const [trackSelections, setTrackSelections] = useState<Record<string, { primary: string; secondary: string; remember: boolean }>>({})
  const [busyId, setBusyId] = useState<string | null>(null)

  const runningCovers = covers.filter((c) => c.status === 'running' || c.status === 'ready_a')
  const queuedCovers = covers.filter((c) => c.status === 'queued')
  const needsTrackCovers = covers.filter((c) => c.status === 'needs_track_selection')
  const finishedCovers = covers.filter(
    (c) =>
      c.status === 'needs_review' ||
      c.status === 'completed' ||
      c.status === 'completed_direct_only' ||
      c.status === 'failed' ||
      c.status === 'cancelled',
  )

  const activeCover: V3CoverRecord | null = runningCovers[0] ?? null

  const handleCancel = async (id: string) => {
    setBusyId(id)
    try {
      const r = await v3Api.cancelCover(id)
      upsertCover(r.cover)
    } finally {
      setBusyId(null)
    }
  }

  const handleRetry = async (id: string) => {
    setBusyId(id)
    try {
      const r = await v3Api.retryCover(id)
      upsertCover(r.cover)
    } finally {
      setBusyId(null)
    }
  }

  const handleConfirmTrackSelection = async (cov: V3CoverRecord) => {
    const detail = cov.error_detail
    const sel = trackSelections[cov.id]
    if (!detail || !sel?.primary) return
    setBusyId(cov.id)
    try {
      const stage = detail.stage || 'main'
      const mapping: Record<string, string> =
        stage === 'karaoke'
          ? { lead: sel.primary, ...(sel.secondary ? { backing: sel.secondary } : {}) }
          : stage === 'dereverb'
            ? { dry: sel.primary, ...(sel.secondary ? { reverb: sel.secondary } : {}) }
            : { vocals: sel.primary, ...(sel.secondary ? { instrumental: sel.secondary } : {}) }

      const r = await v3Api.selectTracks(cov.id, {
        stage,
        model_filename: detail.model_filename || stage,
        mapping,
        remember_mapping: sel.remember,
      })
      upsertCover(r.cover)
    } finally {
      setBusyId(null)
    }
  }

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-baseline gap-4">
          <h1 className="m-0 text-[28px] font-semibold tracking-tight text-white">任务队列</h1>
          <span className="text-xs text-[#8b94ab]">
            {runningCovers.length} 个生成中 · {queuedCovers.length} 个等待中
          </span>
        </div>

        <V3PrimaryButton onClick={() => navigate('/')}>
          <Plus className="h-4 w-4" />
          <span>新建翻唱</span>
        </V3PrimaryButton>
      </div>

      {/* Recoverable Track Selection Banners (M0-01 + M2-01) */}
      {needsTrackCovers.map((cov) => {
        const candidates = cov.error_detail?.candidates || []
        const sel = trackSelections[cov.id] || {
          primary: candidates[0]?.filename || '',
          secondary: candidates[1]?.filename || '',
          remember: true,
        }
        return (
          <section key={cov.id} className="v3-card border-[#f59e0b]/45 p-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="flex items-start gap-3">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#fbbf24]" />
                <div>
                  <div className="text-sm font-semibold text-white">
                    {cov.title} · 需要选择音轨
                  </div>
                  <p className="mt-1 text-xs text-[#cbd5e1]">{cov.error}</p>
                </div>
              </div>
              <V3GhostButton onClick={() => void handleCancel(cov.id)}>取消任务</V3GhostButton>
            </div>

            {candidates.length > 0 && (
              <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-[11px] text-[#9aa4bd]">指定主唱 / 干声轨</label>
                  <select
                    value={sel.primary}
                    onChange={(e) =>
                      setTrackSelections((prev) => ({
                        ...prev,
                        [cov.id]: { ...sel, primary: e.target.value },
                      }))
                    }
                    className="mt-1 w-full rounded-xl border border-[#2a3146] bg-[#10131a] px-3 py-2 text-xs text-white"
                  >
                    {candidates.map((c) => (
                      <option key={c.path} value={c.filename}>
                        {c.filename} {c.raw_tag ? `(${c.raw_tag})` : ''}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] text-[#9aa4bd]">指定伴奏 / 和声 / 残响轨</label>
                  <select
                    value={sel.secondary}
                    onChange={(e) =>
                      setTrackSelections((prev) => ({
                        ...prev,
                        [cov.id]: { ...sel, secondary: e.target.value },
                      }))
                    }
                    className="mt-1 w-full rounded-xl border border-[#2a3146] bg-[#10131a] px-3 py-2 text-xs text-white"
                  >
                    <option value="">（无）</option>
                    {candidates.map((c) => (
                      <option key={c.path} value={c.filename}>
                        {c.filename} {c.raw_tag ? `(${c.raw_tag})` : ''}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[#9aa4bd]">
                <input
                  type="checkbox"
                  checked={sel.remember}
                  onChange={(e) =>
                    setTrackSelections((prev) => ({
                      ...prev,
                      [cov.id]: { ...sel, remember: e.target.checked },
                    }))
                  }
                  className="accent-[#6370f8]"
                />
                <span>记住当前模型的音轨映射（后续自动套用）</span>
              </label>

              <V3PrimaryButton
                disabled={!sel.primary || busyId === cov.id}
                onClick={() => void handleConfirmTrackSelection(cov)}
              >
                确认音轨并继续
              </V3PrimaryButton>
            </div>
          </section>
        )
      })}

      {/* Active Running Task Card */}
      {activeCover && (
        <section className="v3-card p-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex items-center gap-4">
              <V3CoverArt seed={activeCover.id + activeCover.title} size={56} />
              <div>
                <div className="flex items-center gap-2.5">
                  <span className="text-lg font-semibold text-white">{activeCover.title}</span>
                  <span className="rounded-md border border-[#2c3347] bg-[#171b26] px-2 py-0.5 text-[11px] text-[#a5b0c7]">
                    {(activeCover.artifacts?.effective_input_mode || activeCover.detected_input_mode) === 'full_song'
                      ? '整曲'
                      : '干声'}
                  </span>
                </div>
                <div className="mt-1 text-xs text-[#8b94ab]">
                  {activeCover.model_name || '默认模型'} · {activeCover.auto_refine ? '自动精修' : '直接换声'}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {activeCover.playable_a && (
                <V3GhostButton onClick={() => navigate(`/review/${activeCover.id}`)}>
                  <Play className="h-3.5 w-3.5 text-[#34d399]" />
                  <span>直出 A 已就绪，立即试听</span>
                </V3GhostButton>
              )}
              <V3GhostButton
                disabled={busyId === activeCover.id}
                onClick={() => void handleCancel(activeCover.id)}
              >
                <XCircle className="h-3.5 w-3.5" />
                <span>取消任务</span>
              </V3GhostButton>
            </div>
          </div>

          {/* Progress Header + Bar */}
          <div className="mt-6 flex items-baseline justify-between gap-4">
            <div className="flex items-center gap-2.5 text-sm">
              <Sparkles className="h-4 w-4 text-[#8691ff]" />
              <span className="font-medium text-white">
                {activeCover.stages?.[activeCover.current_stage]?.label || '处理中'}
              </span>
              {activeCover.logs.length > 0 && (
                <span className="truncate text-xs text-[#8b94ab]">
                  {activeCover.logs[activeCover.logs.length - 1]?.message}
                </span>
              )}
            </div>
            <span className="text-2xl font-semibold tabular-nums text-[#8d97ff]">
              {Math.round(activeCover.progress)}%
            </span>
          </div>

          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-[#202536]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#5865f2] to-[#8b94ff] transition-all duration-200"
              style={{ width: `${Math.max(4, Math.min(100, Math.round(activeCover.progress)))}%` }}
            />
          </div>

          {/* 5-Stage Canonical Stepper */}
          <div className="mt-6 grid grid-cols-5 gap-2">
            {CANONICAL_STEPS.map((step) => {
              const st = activeCover.stages?.[step.key]?.status || 'pending'
              const done = st === 'succeeded'
              const running = st === 'running'
              const skipped = st === 'skipped'
              return (
                <div key={step.key} className="flex items-center gap-2">
                  <div
                    className={cn(
                      'flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold',
                      done
                        ? 'bg-[#6370f8]/25 text-[#9aa5ff]'
                        : running
                          ? 'bg-[#6370f8] text-white shadow-[0_0_12px_rgba(99,112,248,0.65)]'
                          : 'border border-[#2b3146] bg-[#141822] text-[#64748b]',
                    )}
                  >
                    {done ? <Check className="h-3.5 w-3.5" /> : step.index}
                  </div>
                  <span
                    className={cn(
                      'truncate text-xs',
                      running
                        ? 'font-medium text-white'
                        : done
                          ? 'text-[#a5b0c7]'
                          : skipped
                            ? 'text-[#4c5468] line-through'
                            : 'text-[#64748b]',
                    )}
                  >
                    {step.label}
                  </span>
                </div>
              )
            })}
          </div>

          {/* Expandable Logs / Resource Details */}
          <div className="mt-4 border-t border-[#1e2331] pt-3">
            <button
              type="button"
              onClick={() => setLogsExpanded((v) => !v)}
              className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-[#8b94ab] hover:text-white"
            >
              <ChevronDown className={cn('h-3.5 w-3.5 transition-transform', logsExpanded && 'rotate-180')} />
              <span>进度详情与本机日志 ({activeCover.logs.length})</span>
            </button>
            {logsExpanded && (
              <div className="mt-2.5 max-h-44 overflow-y-auto rounded-xl border border-[#1f2433] bg-[#0b0e14] p-3 font-mono text-[11px] text-[#94a3b8]">
                {activeCover.logs.slice(-40).map((lg, i) => (
                  <div key={i} className={lg.level === 'error' ? 'text-[#fb7185]' : undefined}>
                    [{lg.ts?.slice(11, 19) || '--:--:--'}] {lg.message}
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      {/* Upcoming Queue */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="m-0 text-base font-semibold text-white">接下来</h2>
          <span className="text-xs text-[#7c859c]">本机逐个处理，可继续添加任务</span>
        </div>

        {queuedCovers.length === 0 ? (
          <div className="v3-card px-5 py-6 text-center text-xs text-[#64748b]">
            当前没有排队等待的任务
          </div>
        ) : (
          <div className="v3-card divide-y divide-[#1e2331]">
            {queuedCovers.map((cov) => (
              <div
                key={cov.id}
                className="grid grid-cols-1 items-center gap-3 px-5 py-3.5 sm:grid-cols-[minmax(200px,1.5fr)_130px_120px_90px_auto]"
              >
                <div className="flex items-center gap-3.5">
                  <V3CoverArt seed={cov.id + cov.title} size={42} />
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium text-white">{cov.title}</div>
                    <div className="mt-0.5 text-xs text-[#7c859c]">
                      {cov.detected_input_mode === 'full_song' ? '整曲' : '干声'}
                    </div>
                  </div>
                </div>
                <div className="truncate text-xs text-[#9aa4bd]">{cov.model_name || '默认模型'}</div>
                <div>
                  <V3StatusBadge cover={cov} />
                </div>
                <div className="text-xs text-[#7c859c]">{cov.auto_refine ? '自动精修' : '直接换声'}</div>
                <div className="flex justify-end">
                  <V3GhostButton
                    disabled={busyId === cov.id}
                    onClick={() => void handleCancel(cov.id)}
                  >
                    取消排队
                  </V3GhostButton>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Recently Completed / History */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="m-0 text-base font-semibold text-white">最近完成</h2>
          <span className="inline-flex items-center gap-1.5 text-xs text-[#7c859c]">
            <History className="h-3.5 w-3.5" />
            <span>历史记录</span>
          </span>
        </div>

        {finishedCovers.length === 0 ? (
          <div className="v3-card px-5 py-6 text-center text-xs text-[#64748b]">
            暂无历史完成记录
          </div>
        ) : (
          <div className="v3-card divide-y divide-[#1e2331]">
            {finishedCovers.map((cov) => (
              <div
                key={cov.id}
                className="grid grid-cols-1 items-center gap-3 px-5 py-3.5 sm:grid-cols-[minmax(200px,1.5fr)_130px_180px_90px_auto]"
              >
                <div className="flex items-center gap-3.5">
                  <V3CoverArt seed={cov.id + cov.title} size={42} />
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium text-white">{cov.title}</div>
                    <div className="mt-0.5 truncate text-xs text-[#7c859c]">
                      {cov.error ? cov.error : cov.detected_input_mode === 'full_song' ? '整曲' : '干声'}
                    </div>
                  </div>
                </div>
                <div className="truncate text-xs text-[#9aa4bd]">{cov.model_name || '默认模型'}</div>
                <div>
                  <V3StatusBadge cover={cov} />
                </div>
                <div className="text-xs text-[#7c859c]">{cov.auto_refine ? '自动精修' : '直接换声'}</div>
                <div className="flex items-center justify-end gap-2">
                  {cov.playable_a && (
                    <V3GhostButton onClick={() => navigate(`/review/${cov.id}`)}>
                      {cov.status === 'needs_review' ? '对比试听' : '精修台'}
                    </V3GhostButton>
                  )}
                  {(cov.status === 'completed' || cov.status === 'completed_direct_only' || cov.status === 'needs_review') &&
                    cov.playable_a && (
                      <a
                        href={v3Api.downloadUrl(cov.id)}
                        className="v3-ghost-btn inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium no-underline"
                      >
                        <Download className="h-3.5 w-3.5" />
                        WAV
                      </a>
                    )}
                  {(cov.status === 'failed' || cov.status === 'cancelled' || cov.status === 'completed_direct_only') && (
                    <V3GhostButton
                      disabled={busyId === cov.id}
                      onClick={() => void handleRetry(cov.id)}
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      重试
                    </V3GhostButton>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}
