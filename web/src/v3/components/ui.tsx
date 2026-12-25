import * as SwitchPrimitive from '@radix-ui/react-switch'
import {
  AlertTriangle,
  AudioLines,
  CheckCircle2,
  Clock,
  Headphones,
  Loader2,
  XCircle,
} from 'lucide-react'
import { motion } from 'motion/react'
import React from 'react'
import type { V3CoverRecord, V3CoverStatus } from '../../api/v3'
import { cn } from '../lib/cn'

export function V3Switch({
  checked,
  onCheckedChange,
  disabled,
  id,
  label,
}: {
  checked: boolean
  onCheckedChange: (checked: boolean) => void
  disabled?: boolean
  id?: string
  label?: string
}) {
  return (
    <SwitchPrimitive.Root
      id={id}
      aria-label={label}
      checked={checked}
      disabled={disabled}
      onCheckedChange={onCheckedChange}
      className={cn(
        'relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full border transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#6370f8]/60 disabled:cursor-not-allowed disabled:opacity-45',
        checked ? 'border-[#7c86ff]/40 bg-[#6370f8]' : 'border-[#2f364b] bg-[#1e2331]',
      )}
    >
      <SwitchPrimitive.Thumb
        className={cn(
          'pointer-events-none block h-4 w-4 rounded-full bg-white shadow transition-transform duration-150',
          checked ? 'translate-x-5.5' : 'translate-x-1',
        )}
      />
    </SwitchPrimitive.Root>
  )
}

export function V3PrimaryButton({
  children,
  className,
  disabled,
  onClick,
  type = 'button',
}: {
  children: React.ReactNode
  className?: string
  disabled?: boolean
  onClick?: () => void
  type?: 'button' | 'submit'
}) {
  return (
    <motion.button
      type={type}
      whileTap={disabled ? undefined : { scale: 0.98 }}
      transition={{ duration: 0.12 }}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        'v3-primary-btn inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-medium',
        className,
      )}
    >
      {children}
    </motion.button>
  )
}

export function V3GhostButton({
  children,
  className,
  disabled,
  onClick,
  type = 'button',
  title,
}: {
  children: React.ReactNode
  className?: string
  disabled?: boolean
  onClick?: () => void
  type?: 'button' | 'submit'
  title?: string
}) {
  return (
    <motion.button
      type={type}
      title={title}
      whileTap={disabled ? undefined : { scale: 0.98 }}
      transition={{ duration: 0.12 }}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        'v3-ghost-btn inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-medium',
        className,
      )}
    >
      {children}
    </motion.button>
  )
}

const COVER_PALETTES = [
  ['#2563eb', '#6370f8', '#c084fc'],
  ['#e07a5f', '#d97757', '#4f46e5'],
  ['#0f766e', '#2dd4bf', '#3b82f6'],
  ['#7c3aed', '#6366f1', '#ec4899'],
  ['#1d4ed8', '#38bdf8', '#818cf8'],
]

function hashStr(s: string): number {
  let h = 2166136261
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return Math.abs(h)
}

/** Deterministic studio abstract wave cover art matching V3 design mockups. */
export function V3CoverArt({
  seed,
  size = 44,
  className,
}: {
  seed: string
  size?: number
  className?: string
}) {
  const idx = hashStr(seed || 'vca') % COVER_PALETTES.length
  const [c1, c2, c3] = COVER_PALETTES[idx]
  const gradId = `v3g_${idx}_${size}`
  return (
    <div
      style={{ width: size, height: size }}
      className={cn('relative shrink-0 overflow-hidden rounded-xl border border-white/10', className)}
    >
      <svg viewBox="0 0 100 100" width={size} height={size} className="block h-full w-full">
        <defs>
          <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor={c1} />
            <stop offset="55%" stopColor={c2} />
            <stop offset="100%" stopColor={c3} />
          </linearGradient>
        </defs>
        <rect width="100" height="100" fill={`url(#${gradId})`} />
        {[12, 24, 36, 48, 60, 72, 84].map((y, i) => (
          <path
            key={y}
            d={`M -10 ${y} Q 30 ${y - 16 + (i % 3) * 6}, 60 ${y + 6} T 115 ${y - 8}`}
            fill="none"
            stroke="rgba(255,255,255,0.28)"
            strokeWidth="1.4"
          />
        ))}
      </svg>
    </div>
  )
}

export function formatDuration(sec?: number | null): string {
  if (!sec || !Number.isFinite(sec) || sec <= 0) return '00:00'
  const total = Math.round(sec)
  const m = Math.floor(total / 60)
  const s = total % 60
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export function V3StatusBadge({ cover }: { cover: V3CoverRecord }) {
  const st: V3CoverStatus = cover.status
  if (st === 'running' || st === 'ready_a') {
    const label =
      cover.current_stage === 'prepare'
        ? '素材准备'
        : cover.current_stage === 'base_convert'
          ? '正在换声'
          : cover.current_stage === 'phrase_check'
            ? '逐句检查'
            : cover.current_stage === 'local_refine'
              ? '局部精修'
              : '结果整理'
    return (
      <span className="inline-flex items-center gap-2 text-xs text-[#9aa5ff]">
        <AudioLines className="h-3.5 w-3.5 animate-pulse text-[#7c86ff]" />
        <span>{label}</span>
        <span className="h-1.5 w-16 overflow-hidden rounded-full bg-[#242a3d]">
          <span
            className="block h-full rounded-full bg-[#6370f8] transition-all duration-200"
            style={{ width: `${Math.max(4, Math.min(100, Math.round(cover.progress)))}%` }}
          />
        </span>
        <span className="tabular-nums text-[#8b94ab]">{Math.round(cover.progress)}%</span>
      </span>
    )
  }
  if (st === 'queued') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-[#94a3b8]">
        <Clock className="h-3.5 w-3.5 text-[#64748b]" />
        <span>排队中</span>
      </span>
    )
  }
  if (st === 'needs_review') {
    const cnt = cover.pending_review_count ?? cover.flagged_count ?? 0
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#fbbf24]">
        <Headphones className="h-3.5 w-3.5" />
        <span>{cnt > 0 ? `${cnt} 句待试听` : '待对比试听'}</span>
      </span>
    )
  }
  if (st === 'needs_track_selection') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#fb923c]">
        <AlertTriangle className="h-3.5 w-3.5" />
        <span>需要选择音轨</span>
      </span>
    )
  }
  if (st === 'completed_direct_only') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#34d399]">
        <CheckCircle2 className="h-3.5 w-3.5" />
        <span>已完成直出（精修未执行）</span>
      </span>
    )
  }
  if (st === 'completed') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#34d399]">
        <CheckCircle2 className="h-3.5 w-3.5" />
        <span>已完成</span>
      </span>
    )
  }
  if (st === 'cancelled') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-[#64748b]">
        <XCircle className="h-3.5 w-3.5" />
        <span>已取消</span>
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#fb7185]">
      <AlertTriangle className="h-3.5 w-3.5" />
      <span>失败</span>
    </span>
  )
}

export function V3Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs text-[#8b94ab]">
      <Loader2 className="h-3.5 w-3.5 animate-spin text-[#7c86ff]" />
      {label && <span>{label}</span>}
    </span>
  )
}
