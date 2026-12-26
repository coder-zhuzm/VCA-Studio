import { LyricsLookup, lyricTitleSeed } from '../../components/LyricsLookup'
import * as Collapsible from '@radix-ui/react-collapsible'
import * as Dialog from '@radix-ui/react-dialog'
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import {
  ArrowRight,
  ChevronDown,
  ChevronRight,
  Download,
  FileAudio,
  FolderOpen,
  Mic,
  MoreHorizontal,
  Music,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Save,
  Sliders,
  Upload,
  X,
} from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import React, { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  type V3CoverRecord,
  type V3DetectionResult,
  type V3InputMode,
  type V3LibrarySong,
  uploadV3AudioWithProgress,
  v3Api,
} from '../../api/v3'
import {
  V3CoverArt,
  V3GhostButton,
  V3PrimaryButton,
  V3StatusBadge,
  V3Switch,
  formatDuration,
} from '../components/ui'
import { cn } from '../lib/cn'
import { useV3Store } from '../store/useV3Store'

interface LyricDraft {
  text: string
  title: string
  artist: string
}

const emptyLyricDraft = (): LyricDraft => ({ text: '', title: '', artist: '' })

interface StagedAudio {
  id: string
  path: string
  filename: string
  detection: V3DetectionResult | null
  peaks: number[]
  durationSec: number
  sampleRate: number
  previewUrl: string
  clientRequestId: string
  lyrics: LyricDraft
}

export function V3Home() {
  const navigate = useNavigate()
  const {
    offlineStatus,
    models,
    selectedModelId,
    preset,
    covers,
    loadModels,
    selectModel,
    updatePreset,
    resetPreset,
    saveCurrentPreset,
    upsertCover,
  } = useV3Store()

  const [inputMode, setInputMode] = useState<V3InputMode>('auto')
  const [autoRefine, setAutoRefine] = useState(true)
  const [stagedFiles, setStagedFiles] = useState<StagedAudio[]>([])
  const [accompaniment, setAccompaniment] = useState<{ path: string; filename: string } | null>(null)
  const [lyricsOpen, setLyricsOpen] = useState(false)
  const [lyricsTrackId, setLyricsTrackId] = useState<string | null>(null)
  const [unboundLyrics, setUnboundLyrics] = useState<LyricDraft>(emptyLyricDraft)
  const [advancedOpen, setAdvancedOpen] = useState(false)

  const [uploadingPct, setUploadingPct] = useState<number | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: 'info' | 'error' | 'success'; text: string } | null>(null)

  // Local audio preview playback for staged file
  const [previewPlaying, setPreviewPlaying] = useState(false)
  const [previewTime, setPreviewTime] = useState(0)
  const previewAudioRef = useRef<HTMLAudioElement | null>(null)

  // Quick model import modal for first-time users with no models
  const [importOpen, setImportOpen] = useState(false)
  const [importName, setImportName] = useState('')
  const [importPth, setImportPth] = useState<File | null>(null)
  const [importIndex, setImportIndex] = useState<File | null>(null)
  const [importingModel, setImportingModel] = useState(false)

  // Local curated song library (Q10 — independent toggle, strictly local)
  const [libraryEnabled, setLibraryEnabled] = useState(true)
  const [librarySongs, setLibrarySongs] = useState<V3LibrarySong[]>([])
  const [libraryBusyId, setLibraryBusyId] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const accInputRef = useRef<HTMLInputElement | null>(null)

  const selectedModel = models.find((m) => m.id === selectedModelId) ?? null
  const primaryStaged = stagedFiles[0] ?? null
  const lyricTrack = stagedFiles.find(f => f.id === lyricsTrackId) ?? primaryStaged
  const lyricDraft = lyricTrack?.lyrics ?? unboundLyrics
  const filledLyricsCount = stagedFiles.filter(f => f.lyrics.text.trim()).length
  const updateLyricDraft = (patch: Partial<LyricDraft>) => {
    if (submitting || uploadingPct !== null) return
    const id = lyricTrack?.id
    if (id) setStagedFiles(prev => prev.map(f => f.id === id ? { ...f, lyrics: { ...f.lyrics, ...patch } } : f))
    else setUnboundLyrics(prev => ({ ...prev, ...patch }))
  }

  const refreshLibrary = async () => {
    try {
      const res = await v3Api.listLibrary(60)
      setLibraryEnabled(res.library_enabled)
      setLibrarySongs(res.songs || [])
    } catch {
      // non-blocking
    }
  }

  useEffect(() => {
    void refreshLibrary()
    return () => {
      stagedFiles.forEach((f) => {
        if (f.previewUrl.startsWith('blob:')) URL.revokeObjectURL(f.previewUrl)
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleReuseLibrarySong = async (song: V3LibrarySong) => {
    if (libraryBusyId) return
    if (!selectedModelId && models.length === 0) {
      setImportOpen(true)
      setFeedback({ kind: 'info', text: '请先导入一个本地 RVC 声音模型（.pth）' })
      return
    }
    setLibraryBusyId(song.id)
    setFeedback(null)
    try {
      const res = await v3Api.createCoverFromLibrary(song.id, {
        model_id: selectedModelId,
        preset,
        auto_refine: autoRefine,
      })
      upsertCover(res.cover)
      setFeedback({
        kind: 'success',
        text: `已复用「${song.title}」干轨与人工校对加入队列（使用当前模型重新换声，跳过分离与识词）`,
      })
      await refreshLibrary()
    } catch (err) {
      setFeedback({ kind: 'error', text: `曲库复用失败：${String(err)}` })
    } finally {
      setLibraryBusyId(null)
    }
  }

  const handleToggleLibrary = async (next: boolean) => {
    try {
      const res = await v3Api.setLibraryEnabled(next)
      setLibraryEnabled(res.library_enabled)
      if (res.library_enabled) await refreshLibrary()
    } catch (err) {
      setFeedback({ kind: 'error', text: `切换曲库开关失败：${String(err)}` })
    }
  }

  const handleSaveCoverToLibrary = async (cov: V3CoverRecord) => {
    try {
      const res = await v3Api.saveLibraryFromCover(cov.id, {
        title: cov.title,
        license_note: '用户本地已授权素材',
      })
      setFeedback({ kind: 'success', text: `已将「${res.song.title}」保存至本地精修曲库（v${res.song.active_version}）` })
      await refreshLibrary()
    } catch (err) {
      setFeedback({ kind: 'error', text: `存入本地曲库失败：${String(err)}` })
    }
  }

  const handleStageFiles = async (fileList: FileList | File[]) => {
    if (submitting || uploadingPct !== null) return
    const files = Array.from(fileList).filter((f) => /\.(wav|flac|mp3|m4a|ogg|aac)$/i.test(f.name))
    if (files.length === 0) {
      setFeedback({ kind: 'error', text: '请选择支持的音频文件（WAV / FLAC / MP3 / M4A / OGG）' })
      return
    }
    setFeedback(null)
    setUploadingPct(1)
    try {
      const added: StagedAudio[] = []
      for (let i = 0; i < files.length; i++) {
        const f = files[i]
        const res = await uploadV3AudioWithProgress(f, 'source', (pct) => {
          const overall = Math.round(((i + pct / 100) / files.length) * 100)
          setUploadingPct(overall)
        })
        const id = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}_${i}_${Math.random().toString(36).slice(2, 12)}`
        added.push({
          id,
          path: res.path,
          filename: res.filename,
          detection: res.detection ?? null,
          peaks: res.peaks?.peaks ?? [],
          durationSec: res.detection?.duration_sec ?? res.peaks?.duration_sec ?? 0,
          sampleRate: res.detection?.sample_rate ?? res.peaks?.sample_rate ?? 48000,
          previewUrl: URL.createObjectURL(f),
          clientRequestId: `v3_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
          lyrics: {
            text: '',
            title: (res.metadata?.title?.trim() || lyricTitleSeed(res.filename)).slice(0, 160),
            artist: (res.metadata?.artist?.trim() || '').slice(0, 120),
          },
        })
      }
      // The explicit pre-import draft is bound once, to the first subsequently
      // selected track only; newly appended tracks always start empty.
      if (stagedFiles.length === 0) {
        const first = added[0]
        first.lyrics = {
          text: unboundLyrics.text,
          title: unboundLyrics.title.trim() ? unboundLyrics.title : first.lyrics.title,
          artist: unboundLyrics.artist.trim() || first.lyrics.artist,
        }
        setLyricsTrackId(first.id)
        setUnboundLyrics(emptyLyricDraft())
      }
      setStagedFiles((prev) => [...prev, ...added])
    } catch (err) {
      setFeedback({ kind: 'error', text: `导入音频失败：${String(err)}` })
    } finally {
      setUploadingPct(null)
    }
  }

  const handleStageAccompaniment = async (file: File | null) => {
    if (!file || submitting || uploadingPct !== null) return
    setUploadingPct(5)
    try {
      const res = await uploadV3AudioWithProgress(file, 'accompaniment', setUploadingPct)
      setAccompaniment({ path: res.path, filename: res.filename })
      setFeedback({ kind: 'info', text: `已为本曲绑定伴奏：${res.filename}` })
    } catch (err) {
      setFeedback({ kind: 'error', text: `伴奏导入失败：${String(err)}` })
    } finally {
      setUploadingPct(null)
    }
  }

  const togglePreview = () => {
    const el = previewAudioRef.current
    if (!el) return
    if (previewPlaying) {
      el.pause()
      setPreviewPlaying(false)
    } else {
      void el.play()
      setPreviewPlaying(true)
    }
  }

  const clearStaged = () => {
    if (previewAudioRef.current) {
      previewAudioRef.current.pause()
    }
    setPreviewPlaying(false)
    setPreviewTime(0)
    stagedFiles.forEach((f) => {
      if (f.previewUrl.startsWith('blob:')) URL.revokeObjectURL(f.previewUrl)
    })
    setStagedFiles([])
    setAccompaniment(null)
    setLyricsTrackId(null)
    setUnboundLyrics(emptyLyricDraft())
  }

  const handleEnqueue = async () => {
    if (stagedFiles.length === 0 || submitting || uploadingPct !== null) return
    if (!selectedModelId && models.length === 0) {
      setImportOpen(true)
      setFeedback({ kind: 'info', text: '请先导入一个本地 RVC 声音模型（.pth）' })
      return
    }
    setSubmitting(true)
    setFeedback(null)
    let queuedCount = 0
    try {
      for (let i = 0; i < stagedFiles.length; i++) {
        const item = stagedFiles[i]
        const res = await v3Api.createCover({
          source_audio_path: item.path,
          input_mode: inputMode,
          auto_refine: autoRefine,
          model_id: selectedModelId,
          preset,
          accompaniment_path: i === 0 && accompaniment ? accompaniment.path : '',
          lyrics_text: item.lyrics.text,
          client_request_id: item.clientRequestId,
          save_model_preset: true,
        })
        upsertCover(res.cover)
        queuedCount += 1
      }
      // Stay on Home, preserve selected model, clear current input per spec 02
      clearStaged()
      setLyricsOpen(false)
      setFeedback({
        kind: 'success',
        text: queuedCount > 1 ? `已将 ${queuedCount} 首歌曲加入本地队列` : '已加入本地队列，可继续投歌或查看进度',
      })
    } catch (err) {
      if (queuedCount > 0) {
        // A successful prefix is already a distinct set of persisted covers.
        // Keep only unsubmitted/failed tracks in the editable staged list so
        // retry cannot silently reuse an earlier idempotency token and lyric draft.
        previewAudioRef.current?.pause()
        setPreviewPlaying(false)
        setPreviewTime(0)
        const queued = new Set(stagedFiles.slice(0, queuedCount).map(f => f.id))
        stagedFiles.slice(0, queuedCount).forEach(f => URL.revokeObjectURL(f.previewUrl))
        setStagedFiles(prev => prev.filter(f => !queued.has(f.id)))
        setLyricsTrackId(prev => prev && queued.has(prev) ? null : prev)
        setAccompaniment(null)
      }
      setFeedback({
        kind: 'error',
        text: queuedCount > 0
          ? `已成功入队 ${queuedCount} 首，未入队歌曲和歌词已保留。请重试剩余歌曲：${String(err)}`
          : `入队失败：${String(err)}`,
      })
    } finally {
      setSubmitting(false)
    }
  }

  const handleImportModel = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!importPth) return
    setImportingModel(true)
    try {
      const fd = new FormData()
      fd.append('name', importName.trim() || importPth.name.replace(/\.pth$/i, ''))
      fd.append('sample_rate', '48000')
      fd.append('checkpoint', importPth)
      if (importIndex) fd.append('index_file', importIndex)
      const res = await fetch('/api/models/import_files', { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || '导入失败')
      await loadModels()
      if (data?.model?.id) await selectModel(data.model.id)
      setImportOpen(false)
      setImportName('')
      setImportPth(null)
      setImportIndex(null)
      setFeedback({ kind: 'success', text: `已导入本地声音模型：${data?.model?.name}` })
    } catch (err) {
      setFeedback({ kind: 'error', text: `导入模型失败：${String(err)}` })
    } finally {
      setImportingModel(false)
    }
  }

  const effectiveDetectionHint = (() => {
    if (!primaryStaged) return ''
    if (inputMode === 'dry_vocal') return '已设为干声，跳过分离'
    if (inputMode === 'full_song') return '已设为整曲，将执行三段分离'
    return primaryStaged.detection?.reason || '已识别为干声，跳过分离'
  })()

  const recentCovers = covers.slice(0, 6)

  const renderRowAction = (cov: V3CoverRecord) => {
    if (cov.status === 'needs_review') {
      return (
        <V3GhostButton onClick={() => navigate(`/review/${cov.id}`)}>
          对比试听
        </V3GhostButton>
      )
    }
    if (cov.status === 'needs_track_selection') {
      return (
        <V3GhostButton
          className="border-[#f59e0b]/40 text-[#fbbf24]"
          onClick={() => navigate('/queue')}
        >
          选择音轨
        </V3GhostButton>
      )
    }
    if (cov.status === 'ready_a' && cov.playable_a) {
      return (
        <V3GhostButton onClick={() => navigate(`/review/${cov.id}`)}>
          试听 A
        </V3GhostButton>
      )
    }
    if (cov.status === 'running' || cov.status === 'queued' || cov.status === 'ready_a') {
      return (
        <V3GhostButton onClick={() => navigate('/queue')}>
          查看进度
        </V3GhostButton>
      )
    }
    if (cov.status === 'completed' || cov.status === 'completed_direct_only') {
      return (
        <div className="flex flex-wrap items-center justify-end gap-1.5">
          <V3GhostButton onClick={() => navigate(`/review/${cov.id}`)}>试听/歌词</V3GhostButton>
          <a
            href={v3Api.downloadUrl(cov.id)}
            className="inline-flex items-center gap-1 text-xs text-[#a5aeff] no-underline hover:text-white"
          >
            <Download className="h-3.5 w-3.5" />
            导出 WAV
          </a>
        </div>
      )
    }
    return (
      <V3GhostButton
        onClick={async () => {
          const r = await v3Api.retryCover(cov.id)
          upsertCover(r.cover)
        }}
      >
        重试
      </V3GhostButton>
    )
  }

  return (
    <div className="space-y-8">
      {/* Page Title Header */}
      <div className="flex items-center justify-between">
        <h1 className="m-0 text-[28px] font-semibold tracking-tight text-white">新建翻唱</h1>
        <Link
          to="/workbench"
          className="inline-flex items-center gap-2 rounded-xl border border-transparent px-3 py-1.5 text-sm text-[#9aa4bd] no-underline transition-colors hover:border-[#242a3b] hover:bg-[#161a24] hover:text-white"
        >
          <FolderOpen className="h-4 w-4" />
          <span>打开工程</span>
        </Link>
      </div>

      {/* Main Hero Creation Card */}
      <section className="v3-card p-6">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[248px_1fr]">
          {/* Left: Voice Model Square Cover Card */}
          <div className="relative flex aspect-square flex-col justify-between overflow-hidden rounded-2xl border border-[#2b3454] bg-gradient-to-br from-[#2a3de8] via-[#1c2878] to-[#0f1324] p-4 shadow-lg">
            {/* Ambient wave visual matching mockup */}
            <svg
              viewBox="0 0 240 240"
              className="pointer-events-none absolute inset-0 h-full w-full opacity-35"
              preserveAspectRatio="none"
            >
              {[30, 58, 86, 114, 142, 170, 198].map((y, idx) => (
                <path
                  key={y}
                  d={`M -10 ${y} C 60 ${y - 28 + idx * 4}, 140 ${y + 24}, 250 ${y - 10}`}
                  fill="none"
                  stroke="rgba(196,204,255,0.45)"
                  strokeWidth="1.6"
                />
              ))}
            </svg>

            <div className="relative z-10 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-white/90">
                <Mic className="h-3.5 w-3.5" />
                声音模型
              </span>

              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <button
                    type="button"
                    className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-white/20 bg-black/35 px-3 py-1 text-xs font-medium text-white backdrop-blur-md transition-colors hover:bg-black/55"
                  >
                    <span>切换</span>
                    <ChevronDown className="h-3.5 w-3.5" />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Portal>
                  <DropdownMenu.Content
                    sideOffset={6}
                    align="end"
                    className="vca-v3-root z-50 min-w-[220px] rounded-xl border border-[#2a3146] bg-[#161a24] p-1.5 shadow-2xl"
                  >
                    {models.length === 0 ? (
                      <div className="px-3 py-2 text-xs text-[#8b94ab]">本机暂无模型</div>
                    ) : (
                      models.map((m) => (
                        <DropdownMenu.Item
                          key={m.id}
                          onSelect={() => void selectModel(m.id)}
                          className={cn(
                            'flex cursor-pointer items-center justify-between rounded-lg px-3 py-2 text-xs outline-none transition-colors hover:bg-[#23293b]',
                            m.id === selectedModelId ? 'bg-[#6370f8]/20 text-white' : 'text-[#cbd5e1]',
                          )}
                        >
                          <span className="truncate font-medium">{m.name}</span>
                          <span className="ml-2 text-[10px] text-[#7f89a3]">
                            {Math.round((m.sample_rate || 48000) / 1000)} kHz
                          </span>
                        </DropdownMenu.Item>
                      ))
                    )}
                    <DropdownMenu.Separator className="my-1 h-px bg-[#242a3a]" />
                    <DropdownMenu.Item
                      onSelect={() => setImportOpen(true)}
                      className="flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium text-[#9aa5ff] outline-none hover:bg-[#23293b]"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      导入本地模型 (.pth)
                    </DropdownMenu.Item>
                  </DropdownMenu.Content>
                </DropdownMenu.Portal>
              </DropdownMenu.Root>
            </div>

            <div className="relative z-10">
              {selectedModel ? (
                <>
                  <div className="truncate text-[22px] font-semibold leading-tight text-white">
                    {selectedModel.name}
                  </div>
                  <div className="mt-1 text-xs text-white/70">
                    RVC v2 · {Math.round((selectedModel.sample_rate || 48000) / 1000)} kHz
                  </div>
                </>
              ) : (
                <button
                  type="button"
                  onClick={() => setImportOpen(true)}
                  className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-white/30 bg-black/25 px-3 py-3 text-xs font-medium text-white hover:bg-black/40"
                >
                  <Plus className="h-4 w-4" />
                  导入本地声音模型
                </button>
              )}
            </div>
          </div>

          {/* Right: Input Audio Zone */}
          <div className="flex flex-col justify-between gap-4">
            {/* Top row: label + input mode segmented toggle */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-[15px] font-medium text-white">输入音频</span>
              <div className="inline-flex rounded-xl border border-[#24293a] bg-[#0f1219] p-1">
                {(
                  [
                    { key: 'auto', label: '自动识别' },
                    { key: 'dry_vocal', label: '干声' },
                    { key: 'full_song', label: '整曲' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => setInputMode(opt.key)}
                    className={cn(
                      'cursor-pointer rounded-lg px-3.5 py-1 text-xs font-medium transition-colors duration-150',
                      inputMode === opt.key
                        ? 'bg-[#2a3042] text-white shadow-xs'
                        : 'text-[#8b94ab] hover:text-[#cbd5e1]',
                    )}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Audio Dropzone OR Staged Waveform Card */}
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".wav,.flac,.mp3,.m4a,.ogg,.aac"
              className="hidden"
              onChange={(e) => {
                if (e.target.files) void handleStageFiles(e.target.files)
                e.target.value = ''
              }}
            />
            <input
              ref={accInputRef}
              type="file"
              accept=".wav,.flac,.mp3,.m4a,.ogg,.aac"
              className="hidden"
              onChange={(e) => {
                void handleStageAccompaniment(e.target.files?.[0] ?? null)
                e.target.value = ''
              }}
            />

            {!primaryStaged ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragOver(true)
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragOver(false)
                  if (e.dataTransfer.files) void handleStageFiles(e.dataTransfer.files)
                }}
                onClick={() => fileInputRef.current?.click()}
                className={cn(
                  'v3-subcard flex min-h-[132px] cursor-pointer flex-col items-center justify-center gap-2 border-dashed p-6 text-center transition-colors duration-150',
                  dragOver
                    ? 'border-[#6370f8] bg-[#6370f8]/10'
                    : 'border-[#2b3246] hover:border-[#3d4766] hover:bg-[#131722]',
                )}
              >
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-[#1a1f2e] text-[#8691ff]">
                  <FileAudio className="h-5 w-5" />
                </div>
                <div className="text-sm font-medium text-[#e2e8f0]">
                  拖入干声、ACE 导唱或整首歌曲，或点击选择文件
                </div>
                <div className="text-xs text-[#798299]">
                  支持 WAV / FLAC / MP3，批量拖入多首时自动每首独立排队
                </div>
                {uploadingPct !== null && (
                  <div className="mt-2 flex w-56 items-center gap-2">
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#22283a]">
                      <div
                        className="h-full rounded-full bg-[#6370f8] transition-all duration-150"
                        style={{ width: `${uploadingPct}%` }}
                      />
                    </div>
                    <span className="text-xs tabular-nums text-[#9aa5ff]">{uploadingPct}%</span>
                  </div>
                )}
              </div>
            ) : (
              <div className="v3-subcard p-4">
                <audio
                  ref={previewAudioRef}
                  src={primaryStaged.previewUrl}
                  onTimeUpdate={(e) => setPreviewTime(e.currentTarget.currentTime)}
                  onEnded={() => setPreviewPlaying(false)}
                  className="hidden"
                />
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <Music className="h-4 w-4 shrink-0 text-[#7c86ff]" />
                    <span className="truncate text-sm font-medium text-white">
                      {primaryStaged.filename}
                    </span>
                    <span className="shrink-0 text-xs text-[#7c859c]">
                      {Math.round(primaryStaged.sampleRate / 1000)} kHz
                    </span>
                    {stagedFiles.length > 1 && (
                      <span className="rounded-md bg-[#6370f8]/20 px-2 py-0.5 text-[11px] font-medium text-[#a5aeff]">
                        共 {stagedFiles.length} 首（将分别入队）
                      </span>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      disabled={submitting || uploadingPct !== null}
                      onClick={() => fileInputRef.current?.click()}
                      className="cursor-pointer text-xs text-[#8b94ab] hover:text-white"
                    >
                      继续添加音频
                    </button>
                    <button
                      type="button"
                      disabled={submitting || uploadingPct !== null}
                      aria-label="清空已选音频"
                      onClick={() => {
                        if (!filledLyricsCount || window.confirm('清空全部已选音频，同时移除对应的歌词？')) clearStaged()
                      }}
                      className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[#7c859c] hover:bg-[#1f2433] hover:text-white"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Waveform preview strip */}
                <div className="mt-4 flex items-center gap-4">
                  <button
                    type="button"
                    onClick={togglePreview}
                    aria-label={previewPlaying ? '暂停试听' : '播放试听'}
                    className="flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-full bg-white text-[#0e1015] shadow transition-transform active:scale-95"
                  >
                    {previewPlaying ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
                  </button>

                  <div className="flex h-12 flex-1 items-center gap-[2px] overflow-hidden">
                    {(primaryStaged.peaks.length > 0
                      ? primaryStaged.peaks
                      : Array.from({ length: 72 }, (_, i) => 0.25 + 0.55 * Math.abs(Math.sin(i * 0.35)))
                    ).map((val, idx, arr) => {
                      const ratio = primaryStaged.durationSec > 0 ? previewTime / primaryStaged.durationSec : 0
                      const active = idx / arr.length <= ratio
                      return (
                        <span
                          key={idx}
                          className={cn(
                            'flex-1 rounded-full transition-colors duration-100',
                            active ? 'bg-[#8691ff]' : 'bg-[#4b556b]',
                          )}
                          style={{ height: `${Math.max(12, Math.round(val * 100))}%` }}
                        />
                      )
                    })}
                  </div>

                  <div className="shrink-0 text-right text-xs tabular-nums">
                    <div className="text-[#cbd5e1]">{formatDuration(previewTime)}</div>
                    <div className="text-[#64748b]">{formatDuration(primaryStaged.durationSec)}</div>
                  </div>
                </div>
              </div>
            )}

            {/* Optional accompaniment, lyrics & auto-detection status */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-4">
                <button
                  type="button"
                  onClick={() => accInputRef.current?.click()}
                  className="inline-flex cursor-pointer items-center gap-1.5 text-[#9aa4bd] transition-colors hover:text-white"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>{accompaniment ? `伴奏：${accompaniment.filename}` : '添加伴奏'}</span>
                </button>
                {accompaniment && (
                  <button
                    type="button"
                    onClick={() => setAccompaniment(null)}
                    className="cursor-pointer text-[#64748b] hover:text-[#f87171]"
                  >
                    移除
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => setLyricsOpen((v) => !v)}
                  className="inline-flex cursor-pointer items-center gap-1.5 text-[#9aa4bd] transition-colors hover:text-white"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>{stagedFiles.length > 1 ? `逐首歌词（${filledLyricsCount}/${stagedFiles.length}）` : lyricDraft.text.trim() ? '已填歌词' : '添加歌词'}</span>
                </button>
              </div>

              {effectiveDetectionHint && (
                <span className="text-xs text-[#7f89a3]">{effectiveDetectionHint}</span>
              )}
            </div>

            <AnimatePresence initial={false}>
              {lyricsOpen && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  transition={{ duration: 0.2 }}
                  className="overflow-hidden"
                >
                  <fieldset disabled={submitting || uploadingPct !== null} className="m-0 min-w-0 border-0 p-0">
                    {stagedFiles.length > 1 && (
                      <div className="lyrics-track-list" role="group" aria-label="逐首编辑歌词">
                        {stagedFiles.map((track, i) => (
                          <button key={track.id} type="button"
                            aria-label={`编辑第 ${i + 1} 首歌词：${track.filename}`}
                            aria-pressed={lyricTrack?.id === track.id}
                            title={track.filename}
                            onClick={() => setLyricsTrackId(track.id)}
                          >
                            <span className="lyrics-track-name">{i + 1}. {track.filename}</span>
                            <span className="lyrics-track-status">{track.lyrics.text.trim() ? '已填写' : '待填写'}</span>
                          </button>
                        ))}
                      </div>
                    )}
                    {lyricTrack ? (
                      <p className="text-xs text-[#9aa4bd]">当前歌词绑定第 {stagedFiles.findIndex(f => f.id === lyricTrack.id) + 1} 首，独立入队；切换歌曲时保留已填歌词。</p>
                    ) : (
                      <p className="text-xs text-[#9aa4bd]">可先准备歌词，随后绑定下一批导入的第一首歌。</p>
                    )}
                    <LyricsLookup
                      key={lyricTrack?.id ?? 'no-track'}
                      seed={lyricDraft.title}
                      initialArtist={lyricDraft.artist}
                      onQueryChange={(title, artist) => updateLyricDraft({ title, artist })}
                      duration={lyricTrack?.durationSec}
                      offline={offlineStatus?.offline_mode ?? true}
                      enableAutoMatch={!!lyricTrack}
                      currentText={lyricDraft.text}
                      onApply={text => updateLyricDraft({ text })}
                    />
                    <textarea
                      aria-label="当前歌曲歌词"
                      rows={3}
                      value={lyricDraft.text}
                      onChange={(e) => updateLyricDraft({ text: e.target.value })}
                      placeholder="可选：粘贴纯文本歌词或 [mm:ss.xx] LRC 歌词（留空将自动处理）"
                      className="w-full rounded-xl border border-[#252b3d] bg-[#0f1219] px-3.5 py-2.5 text-xs text-[#e2e8f0] placeholder-[#5e677e] outline-none focus:border-[#6370f8]"
                    />
                  </fieldset>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* Divider + Bottom Action Bar */}
        <Collapsible.Root open={advancedOpen} onOpenChange={setAdvancedOpen}>
          <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-[#1e2331] pt-5">
            <div className="flex items-center gap-3.5">
              <V3Switch label="自动精修" id="v3-auto-refine" checked={autoRefine} onCheckedChange={setAutoRefine} />
              <label htmlFor="v3-auto-refine" className="cursor-pointer">
                <div className="text-sm font-medium text-white">自动精修</div>
                <div className="text-xs text-[#7c859c]">
                  {autoRefine
                    ? '保留原唱表现，只修有问题的乐句'
                    : '已关闭：直接换声出片，不加载 Whisper / SOME / SOFA / SoulX'}
                </div>
              </label>
            </div>

            <div className="flex items-center gap-3">
              <Collapsible.Trigger asChild>
                <button
                  type="button"
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium text-[#9aa4bd] transition-colors hover:bg-[#1a1f2d] hover:text-white"
                >
                  <Sliders className="h-3.5 w-3.5" />
                  <span>高级设置</span>
                  <ChevronDown
                    className={cn(
                      'h-3.5 w-3.5 transition-transform duration-180',
                      advancedOpen && 'rotate-180',
                    )}
                  />
                </button>
              </Collapsible.Trigger>

              <V3PrimaryButton
                disabled={stagedFiles.length === 0 || submitting || uploadingPct !== null}
                onClick={() => void handleEnqueue()}
                className="min-w-[144px] py-2.5 text-[14px]"
              >
                <span>{submitting ? '正在入队...' : '加入队列'}</span>
                <ArrowRight className="h-4 w-4" />
              </V3PrimaryButton>
            </div>
          </div>

          <Collapsible.Content className="overflow-hidden">
            <div className="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-[#22283a] bg-[#10131a] p-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="block text-[11px] text-[#8b94ab]">升降调（半音）</label>
                <input
                  type="number"
                  min={-12}
                  max={12}
                  step={1}
                  value={preset.transpose_semitones}
                  onChange={(e) => updatePreset({ transpose_semitones: Number(e.target.value) || 0 })}
                  className="mt-1.5 w-full rounded-lg border border-[#252c3f] bg-[#161a24] px-3 py-1.5 text-xs text-white outline-none focus:border-[#6370f8]"
                />
              </div>

              <div>
                <label className="block text-[11px] text-[#8b94ab]">
                  索引比例 ({preset.index_rate.toFixed(2)})
                </label>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={preset.index_rate}
                  onChange={(e) => updatePreset({ index_rate: Number(e.target.value) })}
                  className="mt-2.5 w-full accent-[#6370f8]"
                />
              </div>

              <div>
                <label className="block text-[11px] text-[#8b94ab]">
                  清辅音保护 ({preset.protect.toFixed(2)})
                </label>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.01}
                  value={preset.protect}
                  onChange={(e) => updatePreset({ protect: Number(e.target.value) })}
                  className="mt-2.5 w-full accent-[#6370f8]"
                />
              </div>

              <div>
                <label className="block text-[11px] text-[#8b94ab]">
                  音量包络融合 ({preset.rms_mix_rate.toFixed(2)})
                </label>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={preset.rms_mix_rate}
                  onChange={(e) => updatePreset({ rms_mix_rate: Number(e.target.value) })}
                  className="mt-2.5 w-full accent-[#6370f8]"
                />
              </div>

              <div className="sm:col-span-2 lg:col-span-2">
                <label className="block text-[11px] text-[#8b94ab]">自定义导出目录（留空存至工程目录）</label>
                <input
                  type="text"
                  value={preset.output_dir}
                  onChange={(e) => updatePreset({ output_dir: e.target.value })}
                  placeholder="例如 D:\Music\VCA_Exports"
                  className="mt-1.5 w-full rounded-lg border border-[#252c3f] bg-[#161a24] px-3 py-1.5 text-xs text-white placeholder-[#565f75] outline-none focus:border-[#6370f8]"
                />
              </div>

              <div className="flex items-end justify-end gap-2 sm:col-span-2">
                <V3GhostButton onClick={resetPreset}>
                  <RotateCcw className="h-3.5 w-3.5" />
                  恢复默认
                </V3GhostButton>
                <V3GhostButton
                  disabled={!selectedModelId}
                  onClick={async () => {
                    await saveCurrentPreset()
                    setFeedback({ kind: 'success', text: '已保存为当前模型的默认预设' })
                  }}
                >
                  <Save className="h-3.5 w-3.5" />
                  另存预设
                </V3GhostButton>
              </div>
            </div>
          </Collapsible.Content>
        </Collapsible.Root>

        {feedback && (
          <div
            className={cn(
              'mt-4 rounded-xl border px-3.5 py-2.5 text-xs',
              feedback.kind === 'error'
                ? 'border-[#f43f5e]/40 bg-[#f43f5e]/10 text-[#fda4af]'
                : feedback.kind === 'success'
                  ? 'border-[#10b981]/35 bg-[#10b981]/10 text-[#6ee7b7]'
                  : 'border-[#6370f8]/35 bg-[#6370f8]/10 text-[#c7ccff]',
            )}
          >
            {feedback.text}
          </div>
        )}
      </section>

      {/* Recent Tasks List */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="m-0 text-base font-semibold text-white">最近任务</h2>
          <Link
            to="/queue"
            className="inline-flex items-center gap-1 text-xs text-[#8b94ab] no-underline hover:text-white"
          >
            <span>全部任务</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        {recentCovers.length === 0 ? (
          <div className="v3-card flex flex-col items-center justify-center py-12 text-center">
            <p className="m-0 text-sm text-[#8b94ab]">还没有翻唱任务</p>
            <p className="mt-1 text-xs text-[#5d667c]">选好声音模型并拖入音频，点击「加入队列」即可开始</p>
          </div>
        ) : (
          <div className="v3-card divide-y divide-[#1e2331] overflow-hidden">
            {recentCovers.map((cov) => {
              const effMode =
                cov.artifacts?.effective_input_mode ||
                (cov.input_mode === 'auto' ? cov.detected_input_mode : cov.input_mode)
              return (
                <div
                  key={cov.id}
                  className="grid grid-cols-1 items-center gap-3 px-5 py-3.5 transition-colors hover:bg-[#181c26] sm:grid-cols-[minmax(200px,1.5fr)_minmax(110px,0.9fr)_minmax(170px,1.3fr)_92px_auto]"
                >
                  <div className="flex min-w-0 items-center gap-3.5">
                    <V3CoverArt seed={cov.id + cov.title} size={42} />
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium text-white">{cov.title}</div>
                      <div className="mt-0.5 text-xs text-[#7c859c]">
                        {effMode === 'full_song' ? '整曲' : '干声'}
                      </div>
                    </div>
                  </div>

                  <div className="truncate text-xs text-[#9aa4bd]">{cov.model_name || '未指定模型'}</div>

                  <div>
                    <V3StatusBadge cover={cov} />
                  </div>

                  <div className="text-xs text-[#7c859c]">
                    {cov.auto_refine ? '自动精修' : '直接换声'}
                  </div>

                  <div className="flex items-center justify-end gap-2">
                    {renderRowAction(cov)}
                    <DropdownMenu.Root>
                      <DropdownMenu.Trigger asChild>
                        <button
                          type="button"
                          aria-label="更多操作"
                          className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#7c859c] hover:bg-[#232838] hover:text-white"
                        >
                          <MoreHorizontal className="h-4 w-4" />
                        </button>
                      </DropdownMenu.Trigger>
                      <DropdownMenu.Portal>
                        <DropdownMenu.Content
                          align="end"
                          sideOffset={4}
                          className="vca-v3-root z-50 min-w-[150px] rounded-xl border border-[#2a3146] bg-[#161a24] p-1 shadow-xl"
                        >
                          {cov.playable_a && (
                            <DropdownMenu.Item
                              onSelect={() => navigate(`/review/${cov.id}`)}
                              className="cursor-pointer rounded-lg px-3 py-1.5 text-xs text-[#dbe2f2] outline-none hover:bg-[#23293b]"
                            >
                              进入精修台
                            </DropdownMenu.Item>
                          )}
                          {libraryEnabled && cov.artifacts?.lead_dry && (
                            <DropdownMenu.Item
                              onSelect={() => void handleSaveCoverToLibrary(cov)}
                              className="cursor-pointer rounded-lg px-3 py-1.5 text-xs text-[#a5b4fc] outline-none hover:bg-[#23293b]"
                            >
                              存入本地精修曲库
                            </DropdownMenu.Item>
                          )}
                          <DropdownMenu.Item
                            onSelect={() => navigate('/workbench')}
                            className="cursor-pointer rounded-lg px-3 py-1.5 text-xs text-[#dbe2f2] outline-none hover:bg-[#23293b]"
                          >
                            在 V2 工作台打开
                          </DropdownMenu.Item>
                          {(cov.status === 'queued' || cov.status === 'running' || cov.status === 'ready_a') && (
                            <DropdownMenu.Item
                              onSelect={async () => {
                                const r = await v3Api.cancelCover(cov.id)
                                upsertCover(r.cover)
                              }}
                              className="cursor-pointer rounded-lg px-3 py-1.5 text-xs text-[#fb7185] outline-none hover:bg-[#23293b]"
                            >
                              取消任务
                            </DropdownMenu.Item>
                          )}
                        </DropdownMenu.Content>
                      </DropdownMenu.Portal>
                    </DropdownMenu.Root>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* Q10 Local Curated Song Library (Independent Switch, Strictly Local) */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <h2 className="m-0 text-base font-semibold text-white">本地精修曲库</h2>
            <span className="text-xs text-[#7c859c]">仅存本机已授权素材 · 换音色免重复分离与识词</span>
          </div>
          <div className="flex items-center gap-2 text-xs text-[#8b94ab]">
            <span>{libraryEnabled ? '已启用' : '已停用'}</span>
            <V3Switch checked={libraryEnabled} onCheckedChange={(v) => void handleToggleLibrary(v)} />
          </div>
        </div>

        {!libraryEnabled ? (
          <div className="v3-card px-5 py-4 text-xs text-[#64748b]">
            本地精修曲库已通过独立开关停用，不影响主翻唱流程。
          </div>
        ) : librarySongs.length === 0 ? (
          <div className="v3-card px-5 py-5 text-xs text-[#7c859c]">
            暂无已入库曲目。可在精修台或最近任务菜单中点击「存入本地精修曲库」，后续更换音色时直接复用人工校对歌词与干轨。
          </div>
        ) : (
          <div className="v3-card divide-y divide-[#1e2331] overflow-hidden">
            {librarySongs.map((song) => {
              const health = song.current_version?.overall_health || 'ok'
              return (
                <div
                  key={song.id}
                  className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 transition-colors hover:bg-[#181c26]"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="truncate text-sm font-medium text-white">{song.title}</span>
                      <span className="rounded border border-[#2a3146] bg-[#161a24] px-1.5 py-0.5 text-[10px] text-[#9aa4bd]">
                        v{song.active_version}
                      </span>
                      {song.musical_key && (
                        <span className="text-[11px] text-[#8b94ab]">{song.musical_key}</span>
                      )}
                      <span
                        className={cn(
                          'rounded border px-1.5 py-0.5 text-[10px]',
                          health === 'ok'
                            ? 'border-[#34d399]/35 bg-[#34d399]/10 text-[#6ee7b7]'
                            : health === 'changed'
                              ? 'border-[#fbbf24]/35 bg-[#fbbf24]/10 text-[#fbbf24]'
                              : 'border-[#fb7185]/35 bg-[#fb7185]/10 text-[#fda4af]',
                        )}
                      >
                        {health === 'ok' ? '文件完整' : health === 'changed' ? '原文件已变更' : '文件缺失需重定位'}
                      </span>
                    </div>
                    <div className="mt-1 truncate text-xs text-[#7c859c]">
                      {song.license_note || '本地已授权素材'} · 已生成 {song.voice_runs.length} 个音色版本
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <V3GhostButton
                      disabled={health !== 'ok' || libraryBusyId === song.id}
                      onClick={() => void handleReuseLibrarySong(song)}
                    >
                      {libraryBusyId === song.id ? '入队中...' : '用当前模型翻唱'}
                    </V3GhostButton>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* First-Time Local Model Import Modal */}
      <Dialog.Root open={importOpen} onOpenChange={setImportOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-black/65 backdrop-blur-xs" />
          <Dialog.Content className="vca-v3-root fixed top-1/2 left-1/2 z-50 w-[min(460px,92vw)] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-[#293045] bg-[#14171f] p-6 shadow-2xl">
            <div className="flex items-center justify-between">
              <Dialog.Title className="text-base font-semibold text-white">导入本地声音模型</Dialog.Title>
              <Dialog.Close className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#8b94ab] hover:bg-[#222736] hover:text-white">
                <X className="h-4 w-4" />
              </Dialog.Close>
            </div>
            <form onSubmit={handleImportModel} className="mt-4 space-y-4">
              <div>
                <label className="block text-xs text-[#9aa4bd]">模型名称</label>
                <input
                  type="text"
                  value={importName}
                  onChange={(e) => setImportName(e.target.value)}
                  placeholder="例如：余音 / 主声"
                  className="mt-1.5 w-full rounded-xl border border-[#252b3d] bg-[#0f1219] px-3 py-2 text-xs text-white outline-none focus:border-[#6370f8]"
                />
              </div>
              <div>
                <label className="block text-xs text-[#9aa4bd]">RVC v2 权重文件 (.pth) *</label>
                <input
                  type="file"
                  accept=".pth"
                  required
                  onChange={(e) => setImportPth(e.target.files?.[0] ?? null)}
                  className="mt-1.5 block w-full text-xs text-[#cbd5e1]"
                />
              </div>
              <div>
                <label className="block text-xs text-[#9aa4bd]">FAISS 检索索引 (.index，可选)</label>
                <input
                  type="file"
                  accept=".index"
                  onChange={(e) => setImportIndex(e.target.files?.[0] ?? null)}
                  className="mt-1.5 block w-full text-xs text-[#cbd5e1]"
                />
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <V3GhostButton onClick={() => setImportOpen(false)}>取消</V3GhostButton>
                <V3PrimaryButton type="submit" disabled={!importPth || importingModel}>
                  {importingModel ? '正在导入...' : '导入并使用'}
                </V3PrimaryButton>
              </div>
            </form>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  )
}
