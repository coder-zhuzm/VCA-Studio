import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import {
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  History,
  Pause,
  Play,
  RefreshCw,
  Repeat,
  SlidersHorizontal,
  Undo2,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import WaveSurfer from 'wavesurfer.js'
import { type V3CoverRecord, type V3DiagnosticItem, v3Api } from '../../api/v3'
import { F0PhraseCanvas } from '../components/F0PhraseCanvas'
import { V3GhostButton, V3PrimaryButton, formatDuration } from '../components/ui'
import { cn } from '../lib/cn'
import { useV3Store } from '../store/useV3Store'

const ISSUE_LABELS: Record<string, { label: string; color: string }> = {
  harmony_bleed: { label: '和声残留', color: 'text-[#8691ff]' },
  octave_jump: { label: '音高跳变', color: 'text-[#fb7185]' },
  rvc_mumble: { label: '换声吞字', color: 'text-[#fbbf24]' },
  source_mumble: { label: '咬字模糊', color: 'text-[#fbbf24]' },
  inter_phrase_noise: { label: '句缘残响', color: 'text-[#94a3b8]' },
  manual_resing: { label: '手动重做', color: 'text-[#a5b4fc]' },
  clean: { label: '稳定', color: 'text-[#34d399]' },
}

const ACTION_BADGE: Record<string, string> = {
  resing_f0: 'SoulX · F0',
  resing_midi: 'SoulX · MIDI',
  rvc_retry: 'RVC · 参数重试',
  clean_local: '局部清理',
  keep_direct: '直接换声',
}

const CONTEXT_PAD_SEC = 0.5

export function V3Review() {
  const { coverId } = useParams<{ coverId?: string }>()
  const navigate = useNavigate()
  const { covers, upsertCover } = useV3Store()

  const resolvedId = coverId || covers.find((c) => c.status === 'needs_review')?.id || covers[0]?.id || ''
  const [cover, setCover] = useState<V3CoverRecord | null>(null)
  const [loading, setLoading] = useState(false)
  const [peaks, setPeaks] = useState<number[]>([])
  const [durationSec, setDurationSec] = useState(0)

  const [showAllPhrases, setShowAllPhrases] = useState(false)
  const [selectedPhraseId, setSelectedPhraseId] = useState<string>('')
  const [activeSide, setActiveSide] = useState<'A' | 'B'>('B')
  const [loopPhrase, setLoopPhrase] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)

  // Manual resing controls
  const [manualOpen, setManualOpen] = useState(false)
  const [manualAction, setManualAction] = useState('resing_f0')
  const [manualLyrics, setManualLyrics] = useState('')
  const [preflightWarning, setPreflightWarning] = useState<string | null>(null)
  const [resinging, setResinging] = useState(false)
  const [savingDecision, setSavingDecision] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)

  // Dual synced audio elements + WaveSurfer timeline
  const waveContainerRef = useRef<HTMLDivElement | null>(null)
  const wsRef = useRef<WaveSurfer | null>(null)
  const audioARef = useRef<HTMLAudioElement | null>(null)
  const audioBRef = useRef<HTMLAudioElement | null>(null)
  const rafRef = useRef<number | null>(null)

  const fetchCover = useCallback(async (id: string) => {
    if (!id) return
    setLoading(true)
    try {
      const [covRes, pkRes] = await Promise.all([v3Api.getCover(id), v3Api.getPeaks(id, 'direct_a', 220)])
      setCover(covRes.cover)
      upsertCover(covRes.cover)
      setPeaks(pkRes.peaks || [])
      setDurationSec(pkRes.duration_sec || 0)
    } catch (err) {
      setNotice(`加载精修任务失败：${String(err)}`)
    } finally {
      setLoading(false)
    }
  }, [upsertCover])

  useEffect(() => {
    if (resolvedId) void fetchCover(resolvedId)
  }, [resolvedId, fetchCover])

  // Build unified list of phrases (flagged diagnostics + all score phrases)
  const allPhrases = useMemo(() => {
    if (!cover) return []
    const diagsById = new Map<string, V3DiagnosticItem>()
    for (const d of cover.diagnostics || []) {
      diagsById.set(d.phrase_id, d)
    }
    const scorePhrases = cover.score?.phrases || []
    if (scorePhrases.length > 0) {
      return scorePhrases.map((p, idx) => {
        const d = diagsById.get(p.id)
        const raw = String(p.new_lyrics || p.orig_lyrics || d?.lyrics || '').trim()
        const unconfirmed = p.lyrics_source === 'missing' ||
          (/^啦+$/.test(raw) && !['confirmed', 'provided'].includes(p.lyrics_source ?? ''))
        const candidate = cover.artifacts?.candidate_manifest?.[p.id]
        const blocked = unconfirmed && candidate?.action.startsWith('resing_')
        return {
          phrase_id: p.id,
          index: idx,
          start: Number(p.start || 0),
          end: Number(p.end || 0),
          lyrics: unconfirmed ? '' : raw,
          lyrics_source: p.lyrics_source || '',
          lyrics_language: p.lyrics_language || '',
          lyrics_confirmed: p.lyrics_confirmed ?? null,
          issue_type: d?.issue_type || 'clean',
          reason: d?.reason || '发音与音高稳定',
          severity: d?.severity || 'low',
          suggested_action: d?.suggested_action || 'keep_direct',
          flagged: Boolean(d?.flagged),
          candidate_ready: Boolean(candidate?.wav_path && !blocked),
          notes: p.notes || [],
        }
      })
    }
    return (cover.diagnostics || []).map((d, idx) => ({
      ...d,
      index: idx,
      lyrics_source: '',
      lyrics_language: '',
      lyrics_confirmed: null as boolean | null,
      candidate_ready: Boolean(cover.artifacts?.candidate_manifest?.[d.phrase_id]?.wav_path),
      notes: [],
    }))
  }, [cover])

  const flaggedPhrases = useMemo(() => allPhrases.filter((p) => p.flagged), [allPhrases])
  const visibleList = showAllPhrases ? allPhrases : flaggedPhrases.length > 0 ? flaggedPhrases : allPhrases
  const selectedPhrase =
    allPhrases.find((p) => p.phrase_id === selectedPhraseId) ?? flaggedPhrases[0] ?? allPhrases[0] ?? null

  useEffect(() => {
    if (selectedPhrase && selectedPhrase.phrase_id !== selectedPhraseId) {
      setSelectedPhraseId(selectedPhrase.phrase_id)
      setManualLyrics(selectedPhrase.lyrics)
      setActiveSide(selectedPhrase.candidate_ready ? 'B' : 'A')
    }
  }, [selectedPhrase, selectedPhraseId])

  // Initialize WaveSurfer with precomputed peaks so scrubbing never jumps back or downloads huge files eagerly
  useEffect(() => {
    const container = waveContainerRef.current
    const audioA = audioARef.current
    if (!container || !audioA || !cover?.playable_a) return

    wsRef.current?.destroy()
    const ws = WaveSurfer.create({
      container,
      media: audioA,
      peaks: peaks.length > 0 ? [peaks] : undefined,
      duration: durationSec || undefined,
      height: 68,
      waveColor: '#485167',
      progressColor: '#7f89ff',
      cursorColor: '#ffffff',
      cursorWidth: 2,
      barWidth: 2.5,
      barGap: 2,
      barRadius: 2,
      normalize: true,
    })
    ws.on('interaction', (newTime) => {
      setCurrentTime(newTime)
      syncAudioBPosition(newTime)
    })
    wsRef.current = ws
    return () => {
      ws.destroy()
      wsRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cover?.id, cover?.playable_a, peaks.length])

  const fallbackToA = useCallback((b: HTMLAudioElement, reason?: string) => {
    if (audioBRef.current !== b) return
    if (audioARef.current) audioARef.current.muted = false
    b.muted = true
    b.pause()
    setActiveSide('A')
    const fallbackReason = reason || '候选 B 无法播放，已切回 A。请检查歌词后重新生成。'
    setNotice(fallbackReason)
    if (cover && selectedPhrase) {
      const loadedTakeId = b.dataset.takeId || ''
      const mediaErr = b.error ? `MEDIA_ERR_${b.error.code}:${b.error.message || ''}` : ''
      void v3Api
        .reportPlaybackTrace(cover.id, {
          phrase_id: selectedPhrase.phrase_id,
          loaded_take_id: loadedTakeId,
          media_error: mediaErr,
          fallback_to_a: true,
          fallback_reason: fallbackReason,
        })
        .catch(() => {
          // Non-blocking diagnostic trace report
        })
    }
  }, [cover, selectedPhrase])

  const syncAudioBPosition = useCallback(
    (timelineSec: number) => {
      const a = audioARef.current
      const b = audioBRef.current
      if (!a) return
      const hasCand = Boolean(selectedPhrase?.candidate_ready)
      const inPhrase =
        selectedPhrase != null &&
        timelineSec >= selectedPhrase.start &&
        timelineSec < selectedPhrase.end

      if (activeSide === 'B' && hasCand && b && inPhrase) {
        const localT = Math.max(0, timelineSec - selectedPhrase.start)
        if (b.error) {
          fallbackToA(b, `候选 B 媒体解码失败（code=${b.error.code}），已切回 A。`)
          return
        }
        if (b.readyState < 1 || localT >= b.duration) {
          a.muted = false
          b.muted = true
          return
        }
        if (!b.seeking && Math.abs(b.currentTime - localT) > 0.08) b.currentTime = localT
        // Keep A audible until B has buffered data and is actually playing.
        const ready = !a.paused && !b.paused && !b.seeking && !b.ended && b.readyState >= 3
        a.muted = ready
        b.muted = !ready
        if (!a.paused && b.paused && !b.seeking && b.readyState >= 3) {
          void b.play().catch((err) => {
            if (err?.name !== 'AbortError') fallbackToA(b, `候选 B 播放启动失败：${String(err)}`)
          })
        }
      } else {
        a.muted = false
        if (b) {
          b.muted = true
          if (!b.paused) b.pause()
        }
      }
    },
    [activeSide, selectedPhrase, fallbackToA],
  )

  // Live A/B seamless switching WITHOUT resetting playhead or triggering inference!
  useEffect(() => {
    const a = audioARef.current
    if (a) syncAudioBPosition(a.currentTime)
  }, [activeSide, syncAudioBPosition])

  // Continuous playback loop & ±0.5s context loop guard
  useEffect(() => {
    const tick = () => {
      const a = audioARef.current
      if (a && !a.paused) {
        let t = a.currentTime
        if (loopPhrase && selectedPhrase) {
          const loopStart = Math.max(0, selectedPhrase.start - CONTEXT_PAD_SEC)
          const loopEnd = Math.min(durationSec || selectedPhrase.end + CONTEXT_PAD_SEC, selectedPhrase.end + CONTEXT_PAD_SEC)
          if (t >= loopEnd || t < loopStart - 0.15) {
            a.currentTime = loopStart
            t = loopStart
          }
        }
        setCurrentTime(t)
        syncAudioBPosition(t)
      }
      rafRef.current = requestAnimationFrame(tick)
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
    }
  }, [loopPhrase, selectedPhrase, durationSec, syncAudioBPosition])

  const seekTo = useCallback(
    (sec: number) => {
      const a = audioARef.current
      if (!a) return
      const clamped = Math.max(0, durationSec ? Math.min(durationSec, sec) : sec)
      a.currentTime = clamped
      setCurrentTime(clamped)
      syncAudioBPosition(clamped)
    },
    [durationSec, syncAudioBPosition],
  )

  const togglePlay = useCallback(() => {
    const a = audioARef.current
    const b = audioBRef.current
    if (!a) return
    if (!a.paused) {
      a.pause()
      b?.pause()
      setPlaying(false)
      return
    }
    if (loopPhrase && selectedPhrase) {
      const loopStart = Math.max(0, selectedPhrase.start - CONTEXT_PAD_SEC)
      const loopEnd = Math.min(durationSec || selectedPhrase.end + CONTEXT_PAD_SEC, selectedPhrase.end + CONTEXT_PAD_SEC)
      if (a.currentTime < loopStart || a.currentTime >= loopEnd) {
        a.currentTime = loopStart
      }
    }
    void a.play().then(() => {
      setPlaying(true)
      syncAudioBPosition(a.currentTime)
    })
  }, [loopPhrase, selectedPhrase, durationSec, syncAudioBPosition])

  const handleSelectPhrase = (phraseId: string) => {
    const ph = allPhrases.find((p) => p.phrase_id === phraseId)
    setSelectedPhraseId(phraseId)
    if (ph) {
      setManualLyrics(ph.lyrics)
      setActiveSide(ph.candidate_ready ? 'B' : 'A')
      seekTo(Math.max(0, ph.start - CONTEXT_PAD_SEC))
    }
  }

  const handleAdopt = useCallback(
    async (choice: 'A' | 'B', advanceNext: boolean) => {
      if (!cover || !selectedPhrase || savingDecision) return
      setSavingDecision(true)
      setNotice(null)
      try {
        const previewTakeId =
          cover.artifacts?.preview_takes?.[selectedPhrase.phrase_id] ||
          cover.artifacts?.candidate_manifest?.[selectedPhrase.phrase_id]?.take_id ||
          undefined
        const res = await v3Api.setDecision(cover.id, {
          phrase_id: selectedPhrase.phrase_id,
          choice,
          take_id: choice === 'B' ? previewTakeId : null,
          expected_version: cover.version,
        })
        setCover(res.cover)
        upsertCover(res.cover)
        if (advanceNext && visibleList.length > 1) {
          const curIdx = visibleList.findIndex((p) => p.phrase_id === selectedPhrase.phrase_id)
          const next = visibleList[(curIdx + 1) % visibleList.length]
          if (next) {
            setSelectedPhraseId(next.phrase_id)
            setManualLyrics(next.lyrics)
            setActiveSide(next.candidate_ready ? 'B' : 'A')
            seekTo(Math.max(0, next.start - CONTEXT_PAD_SEC))
          }
        }
      } catch (err) {
        setNotice(`保存选择失败：${String(err)}`)
      } finally {
        setSavingDecision(false)
      }
    },
    [cover, selectedPhrase, savingDecision, upsertCover, visibleList, seekTo],
  )

  const handleUndo = useCallback(async () => {
    if (!cover) return
    try {
      const res = await v3Api.undoDecision(cover.id, cover.version)
      setCover(res.cover)
      upsertCover(res.cover)
      if (res.undone) setNotice('已撤销上一次 A/B 选择')
    } catch (err) {
      setNotice(`撤销失败：${String(err)}`)
    }
  }, [cover, upsertCover])

  const needsLyrics = manualAction.startsWith('resing_')
  const handleForceResing = async () => {
    if (!cover || !selectedPhrase || resinging) return
    setResinging(true)
    setNotice(null)
    setPreflightWarning(null)
    try {
      const changedLyrics = needsLyrics && manualLyrics.trim() !== selectedPhrase.lyrics.trim()
        ? manualLyrics.trim() : undefined
      if (changedLyrics) {
        const pf = await v3Api.preflightLyrics(cover.id, {
          phrase_id: selectedPhrase.phrase_id,
          new_lyrics: changedLyrics,
        })
        if (!pf.ok) {
          setPreflightWarning(pf.warning || `最多容纳 ${pf.max_capacity} 字，请调整歌词或时长范围`)
          setNotice(`改词未完成：${pf.warning || '字数超出本句可容纳范围'}`)
          return
        }
      }
      const res = await v3Api.resingPhrase(cover.id, {
        phrase_id: selectedPhrase.phrase_id,
        action: manualAction,
        new_lyrics: changedLyrics,
        expected_version: cover.version,
      })
      setCover(res.cover)
      upsertCover(res.cover)
      setActiveSide('B')
      setManualOpen(false)
      setPreflightWarning(null)
      setNotice(`已为该句生成新候选 B（${ACTION_BADGE[manualAction] || manualAction}），原直出 A 保持只读`)
    } catch (err) {
      setActiveSide('A')
      setNotice(`单句重做失败：${String(err)}`)
    } finally {
      setResinging(false)
    }
  }

  const handleExport = async () => {
    if (!cover || exporting) return
    setExporting(true)
    setNotice(null)
    try {
      const res = await v3Api.exportCover(cover.id, {})
      setCover(res.cover)
      upsertCover(res.cover)
      setNotice(`已导出新版本 v${res.export.version}（替换 ${res.export.replaced_phrases.length} 句），原始 A 可随时回退`)
      window.open(v3Api.downloadUrl(cover.id, res.export.version), '_blank')
    } catch (err) {
      setNotice(`导出失败：${String(err)}`)
    } finally {
      setExporting(false)
    }
  }

  const handleRollback = async (version: number) => {
    if (!cover) return
    try {
      const res = await v3Api.exportCover(cover.id, { rollback_version: version })
      setCover(res.cover)
      upsertCover(res.cover)
      setNotice(`已回退当前导出版本至 v${version}`)
    } catch (err) {
      setNotice(`回退失败：${String(err)}`)
    }
  }

  // Global keyboard shortcuts (Space / A / B / Enter / Ctrl+Z) — STRICTLY disabled in text inputs!
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (
        el &&
        (el.tagName === 'INPUT' ||
          el.tagName === 'TEXTAREA' ||
          el.tagName === 'SELECT' ||
          el.isContentEditable)
      ) {
        return
      }
      if (e.code === 'Space') {
        e.preventDefault()
        togglePlay()
      } else if (e.key === 'a' || e.key === 'A') {
        e.preventDefault()
        setActiveSide('A')
      } else if (e.key === 'b' || e.key === 'B') {
        e.preventDefault()
        if (selectedPhrase?.candidate_ready) setActiveSide('B')
      } else if (e.key === 'Enter') {
        e.preventDefault()
        const choice: 'A' | 'B' = activeSide === 'B' && selectedPhrase?.candidate_ready ? 'B' : 'A'
        void handleAdopt(choice, true)
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        void handleUndo()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [togglePlay, selectedPhrase, activeSide, handleAdopt, handleUndo])

  if (!resolvedId) {
    return (
      <div className="v3-card flex flex-col items-center justify-center py-16 text-center">
        <p className="m-0 text-base font-medium text-white">暂无可精修的翻唱任务</p>
        <p className="mt-1 text-xs text-[#8b94ab]">先在首页提交一条干声或整曲，完成后即可在此 A/B 对比</p>
        <V3PrimaryButton className="mt-5" onClick={() => navigate('/')}>
          前往新建翻唱
        </V3PrimaryButton>
      </div>
    )
  }

  const decisionsMap = cover?.decisions?.phrases || {}
  const undoCount = cover?.decisions?.undo_stack?.length || 0
  const exportVersions = cover?.artifacts?.export_versions || []
  const cleanCount = Math.max(0, allPhrases.length - flaggedPhrases.length)
  const candMeta = selectedPhrase ? cover?.artifacts?.candidate_manifest?.[selectedPhrase.phrase_id] : undefined
  const previewTakeId = selectedPhrase
    ? cover?.artifacts?.preview_takes?.[selectedPhrase.phrase_id] || candMeta?.take_id || ''
    : ''
  const adoptedDecision = selectedPhrase ? decisionsMap[selectedPhrase.phrase_id] : undefined
  const hasUnadoptedPreview = Boolean(
    adoptedDecision?.choice === 'B' &&
      adoptedDecision?.take_id &&
      previewTakeId &&
      adoptedDecision.take_id !== previewTakeId,
  )

  return (
    <div className="space-y-6">
      {/* Hidden synced audio players (Range 206 streaming) */}
      {cover?.playable_a && (
        <audio
          ref={audioARef}
          src={v3Api.audioUrl(cover.id, 'direct_a')}
          preload="metadata"
          onEnded={() => setPlaying(false)}
          className="hidden"
        />
      )}
      {cover && selectedPhrase?.candidate_ready && (
        <audio
          key={`${cover.id}_${selectedPhrase.phrase_id}_${previewTakeId || candMeta?.cache_key || ''}`}
          ref={audioBRef}
          data-take-id={previewTakeId || candMeta?.cache_key || ''}
          src={v3Api.audioUrl(cover.id, 'candidate', selectedPhrase.phrase_id, previewTakeId || undefined)}
          onError={(e) => fallbackToA(e.currentTarget, '候选 B 音频请求或解码失败，已切回 A。')}
          onWaiting={() => { if (audioARef.current) audioARef.current.muted = false }}
          onEnded={() => { if (audioARef.current) audioARef.current.muted = false }}
          preload="auto"
          className="hidden"
        />
      )}

      {/* Top Song Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <Link
            to="/queue"
            className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#232838] bg-[#14171f] text-[#9aa4bd] hover:text-white"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div>
            <div className="flex items-baseline gap-3">
              <h1 className="m-0 text-[24px] font-semibold tracking-tight text-white">
                {cover?.title || (loading ? '加载中...' : '精修台')}
              </h1>
              <span className="text-xs text-[#8b94ab]">
                {cover?.model_name || '默认模型'} · {formatDuration(durationSec)}
              </span>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {exportVersions.length > 0 && (
            <DropdownMenu.Root>
              <DropdownMenu.Trigger asChild>
                <button
                  type="button"
                  className="v3-ghost-btn inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-medium"
                >
                  <History className="h-3.5 w-3.5" />
                  <span>版本 ({exportVersions.length})</span>
                  <ChevronDown className="h-3.5 w-3.5" />
                </button>
              </DropdownMenu.Trigger>
              <DropdownMenu.Portal>
                <DropdownMenu.Content
                  align="end"
                  sideOffset={6}
                  className="vca-v3-root z-50 min-w-[230px] rounded-xl border border-[#2a3146] bg-[#161a24] p-1.5 shadow-2xl"
                >
                  {exportVersions.map((ver) => {
                    const isActive = cover?.artifacts?.active_export_path === ver.path
                    return (
                      <DropdownMenu.Item
                        key={ver.version}
                        onSelect={() => void handleRollback(ver.version)}
                        className="flex cursor-pointer items-center justify-between gap-2 rounded-lg px-3 py-2 text-xs text-[#dbe2f2] outline-none hover:bg-[#23293b]"
                      >
                        <span className="truncate">
                          v{ver.version} · {ver.label}
                        </span>
                        {isActive && <Check className="h-3.5 w-3.5 shrink-0 text-[#34d399]" />}
                      </DropdownMenu.Item>
                    )
                  })}
                </DropdownMenu.Content>
              </DropdownMenu.Portal>
            </DropdownMenu.Root>
          )}

          <V3GhostButton onClick={() => navigate('/workbench')}>打开编辑器</V3GhostButton>

          <V3PrimaryButton disabled={!cover?.playable_a || exporting} onClick={() => void handleExport()}>
            <Download className="h-4 w-4" />
            <span>{exporting ? '正在合成...' : '导出干声 WAV'}</span>
          </V3PrimaryButton>
        </div>
      </div>

      {notice && (
        <div className="rounded-xl border border-[#6370f8]/35 bg-[#6370f8]/10 px-4 py-2.5 text-xs text-[#c7ccff]">
          {notice}
        </div>
      )}

      {/* Full-Song Waveform Timeline Card */}
      <section className="v3-card p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3.5">
            <button
              type="button"
              onClick={togglePlay}
              disabled={!cover?.playable_a}
              className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-white text-[#0e1015] shadow transition-transform active:scale-95 disabled:opacity-40"
            >
              {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
            </button>
            <span className="text-sm font-medium text-white">翻唱结果</span>
            <span className="text-xs tabular-nums text-[#8b94ab]">
              {formatDuration(currentTime)} / {formatDuration(durationSec)}
            </span>
          </div>

          <div className="flex items-center gap-5 text-xs text-[#9aa4bd]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#7f89ff]" />
              无需修复 {cleanCount} 句
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#f59e0b]" />
              建议试听 {flaggedPhrases.length} 句
            </span>
          </div>
        </div>

        {/* Interactive WaveSurfer + Flagged Phrase Markers Overlay */}
        <div className="relative">
          <div ref={waveContainerRef} className="w-full" />
          {durationSec > 0 && (
            <div className="pointer-events-none absolute inset-0">
              {flaggedPhrases.map((p) => {
                const left = `${(p.start / durationSec) * 100}%`
                const width = `${Math.max(0.8, ((p.end - p.start) / durationSec) * 100)}%`
                const isSel = selectedPhrase?.phrase_id === p.phrase_id
                return (
                  <div
                    key={p.phrase_id}
                    style={{ left, width }}
                    className={cn(
                      'absolute top-0 bottom-0 rounded-sm border-l-2 transition-colors',
                      isSel
                        ? 'border-[#8691ff] bg-[#6370f8]/25'
                        : 'border-[#f59e0b] bg-[#f59e0b]/18',
                    )}
                  />
                )
              })}
            </div>
          )}
        </div>
      </section>

      {/* Bottom Two-Column A/B Review Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[310px_1fr]">
        {/* Left: Flagged Phrases & All Phrases Switcher */}
        <aside className="v3-card flex flex-col justify-between p-4">
          <div>
            <div className="mb-3 flex items-center justify-between px-1">
              <span className="text-sm font-semibold text-white">
                {showAllPhrases ? '全部乐句' : '建议试听'}
              </span>
              <span className="text-xs text-[#7c859c]">
                {showAllPhrases ? `${allPhrases.length} 句` : `${flaggedPhrases.length} 句`}
              </span>
            </div>

            <div className="max-h-[340px] space-y-2 overflow-y-auto pr-1">
              {visibleList.length === 0 ? (
                <div className="rounded-xl border border-[#1f2433] bg-[#10131a] p-4 text-center text-xs text-[#7c859c]">
                  暂无乐句数据（关闭精修时仅交付直出 A）
                </div>
              ) : (
                visibleList.map((ph) => {
                  const isSel = selectedPhrase?.phrase_id === ph.phrase_id
                  const issueMeta = ISSUE_LABELS[ph.issue_type] || ISSUE_LABELS.clean
                  const dec = decisionsMap[ph.phrase_id]
                  return (
                    <button
                      key={ph.phrase_id}
                      type="button"
                      onClick={() => handleSelectPhrase(ph.phrase_id)}
                      className={cn(
                        'w-full cursor-pointer rounded-xl border p-3.5 text-left transition-colors duration-150',
                        isSel
                          ? 'border-[#6370f8]/65 bg-[#6370f8]/14'
                          : 'border-[#1f2433] bg-[#10131a] hover:border-[#2e364d]',
                      )}
                    >
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="tabular-nums text-[#8b94ab]">
                          {formatDuration(ph.start)} – {formatDuration(ph.end)}
                        </span>
                        <span className={cn('font-medium', issueMeta.color)}>{issueMeta.label}</span>
                      </div>
                      <div className="mt-1.5 truncate text-sm font-medium text-white">
                        {ph.lyrics || `乐句 ${ph.index + 1}`}
                      </div>
                      {dec && (
                        <div className="mt-1.5 text-[11px] text-[#34d399]">
                          ✓ 已确认采用 {dec.choice} 版
                        </div>
                      )}
                    </button>
                  )
                })
              )}
            </div>
          </div>

          <div className="mt-4 border-t border-[#1e2331] pt-3">
            <button
              type="button"
              onClick={() => setShowAllPhrases((v) => !v)}
              className="flex w-full cursor-pointer items-center justify-between rounded-lg px-2 py-2 text-xs text-[#9aa4bd] hover:bg-[#1a1f2d] hover:text-white"
            >
              <span>
                {showAllPhrases ? `仅看建议试听 · ${flaggedPhrases.length}` : `全部乐句 · ${allPhrases.length}`}
              </span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
            <p className="mt-2 mb-0 px-2 text-[11px] text-[#64748b]">
              未确认的乐句默认保留直接换声版。快捷键：空格播放 · A/B 切换 · 回车采用 · Ctrl+Z 撤销
            </p>
          </div>
        </aside>

        {/* Right: Phrase Comparison Panel */}
        <section className="v3-card flex flex-col justify-between p-5">
          {selectedPhrase ? (
            <>
              <div>
                {/* Header + Mode Pill + A/B Segmented Switch */}
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <h2 className="m-0 text-base font-semibold text-white">乐句对比</h2>
                    <span className="rounded-lg border border-[#2a3146] bg-[#171b26] px-2.5 py-0.5 text-xs text-[#9aa4bd]">
                      {ACTION_BADGE[candMeta?.action || selectedPhrase.suggested_action] || '直接换声'}
                    </span>
                    {selectedPhrase.lyrics_source && (
                      <span className="rounded-lg border border-[#242b3e] bg-[#121621] px-2 py-0.5 text-[11px] text-[#8b94ab]">
                        {selectedPhrase.lyrics_source === 'confirmed'
                          ? '歌词已确认'
                          : selectedPhrase.lyrics_source === 'provided'
                            ? '外部歌词'
                            : selectedPhrase.lyrics_source === 'asr'
                              ? 'ASR 待确认'
                              : selectedPhrase.lyrics_source === 'missing'
                                ? '缺少歌词'
                                : selectedPhrase.lyrics_source}
                        {selectedPhrase.lyrics_language && selectedPhrase.lyrics_language !== 'zh'
                          ? ` · ${selectedPhrase.lyrics_language}`
                          : ''}
                      </span>
                    )}
                  </div>

                  <div className="inline-flex rounded-xl border border-[#24293a] bg-[#0f1219] p-1">
                    <button
                      type="button"
                      onClick={() => setActiveSide('A')}
                      className={cn(
                        'cursor-pointer rounded-lg px-4 py-1.5 text-xs font-medium transition-colors',
                        activeSide === 'A'
                          ? 'bg-[#2a3042] text-white shadow-xs'
                          : 'text-[#8b94ab] hover:text-white',
                      )}
                    >
                      A 直接换声
                    </button>
                    <button
                      type="button"
                      disabled={!selectedPhrase.candidate_ready}
                      onClick={() => setActiveSide('B')}
                      className={cn(
                        'cursor-pointer rounded-lg px-4 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40',
                        activeSide === 'B'
                          ? 'bg-[#2a3042] text-white shadow-xs'
                          : 'text-[#8b94ab] hover:text-white',
                      )}
                    >
                      B 精修换声
                    </button>
                  </div>
                </div>

                {/* Diagnostic Reason Banner */}
                <div className="mb-3 text-xs text-[#8b94ab]">{selectedPhrase.reason}</div>

                {hasUnadoptedPreview && (
                  <div className="mb-3 text-xs leading-5 text-[#9aa5ff]">
                    当前试听的是新生成的候选 B（未采用），导出仍将使用此前已采用的版本；点击「采用 B」后才会切换导出版本。
                  </div>
                )}

                {(!selectedPhrase.lyrics || cover?.artifacts?.refine_skipped_reasons?.[selectedPhrase.phrase_id]) && (
                  <div className="mb-3 text-xs leading-5 text-[#fbbf24]">
                    {!selectedPhrase.lyrics
                      ? '未识别到可信歌词。请在手动调整中填入本句歌词，或选择「仅重跑 RVC」。'
                      : cover?.artifacts?.refine_skipped_reasons?.[selectedPhrase.phrase_id]}
                  </div>
                )}

                {/* Canvas F0 + Per-Character Lyric Strip */}
                <F0PhraseCanvas
                  startSec={selectedPhrase.start}
                  endSec={selectedPhrase.end}
                  currentTimeSec={currentTime}
                  f0Hz={cover?.score?.f0_reference?.hz || []}
                  f0HopSec={cover?.score?.f0_reference?.hop_sec || 0.01}
                  f0OffsetSec={cover?.score?.f0_reference?.start_offset_sec || 0}
                  notes={selectedPhrase.notes || []}
                  activeSide={activeSide}
                  onSeek={seekTo}
                />

                {/* Phrase Playback Controls + Legend */}
                <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <button
                      type="button"
                      onClick={togglePlay}
                      className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-white text-[#0e1015] shadow transition-transform active:scale-95"
                    >
                      {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
                    </button>
                    <button
                      type="button"
                      onClick={() => setLoopPhrase((v) => !v)}
                      className={cn(
                        'inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs transition-colors',
                        loopPhrase
                          ? 'bg-[#6370f8]/15 text-[#9aa5ff]'
                          : 'text-[#7c859c] hover:text-white',
                      )}
                    >
                      <Repeat className="h-3.5 w-3.5" />
                      <span>循环本句（±0.5s 上下文）</span>
                    </button>
                  </div>

                  <div className="flex items-center gap-4 text-[11px] text-[#8b94ab]">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="inline-block h-0.5 w-3.5 bg-[#94a3b8]/60" />
                      原始音高
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="inline-block h-0.5 w-3.5 bg-[#8691ff]" />
                      精修音高
                    </span>
                  </div>
                </div>

                {/* Collapsible Manual Resing Panel (Supports Same-Lyric Force Resing!) */}
                {manualOpen && (
                  <div className="mt-4 space-y-3 rounded-xl border border-[#242b3e] bg-[#10131a] p-4">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <span className="text-xs font-medium text-white">
                        手动重做本句（可保持原词强制重唱，绝不覆盖直出 A）
                      </span>
                      <select
                        value={manualAction}
                        onChange={(e) => setManualAction(e.target.value)}
                        className="rounded-lg border border-[#2a3146] bg-[#161a24] px-2.5 py-1 text-xs text-white"
                      >
                        <option value="resing_f0">SoulX · F0 旋律重唱（保留原唱腔）</option>
                        <option value="resing_midi">SoulX · MIDI 乐谱重唱</option>
                        <option value="rvc_retry">仅重跑 RVC（防吞字参数）</option>
                        <option value="clean_local">句缘温和降噪清理</option>
                      </select>
                    </div>
                    <input
                      type="text"
                      disabled={!needsLyrics}
                      value={manualLyrics}
                      onChange={(e) => {
                        setManualLyrics(e.target.value)
                        if (preflightWarning) setPreflightWarning(null)
                      }}
                      placeholder={needsLyrics ? "请输入本句完整歌词" : "此模式沿用原人声，不改词"}
                      className="w-full rounded-lg border border-[#252c3f] bg-[#161a24] px-3 py-2 text-xs text-white outline-none focus:border-[#6370f8]"
                    />
                    {preflightWarning && (
                      <div className="rounded-lg border border-[#fbbf24]/30 bg-[#fbbf24]/10 px-3 py-2 text-xs text-[#fbbf24]">
                        {preflightWarning}
                      </div>
                    )}
                    <div className="flex justify-end gap-2">
                      <V3GhostButton onClick={() => setManualOpen(false)}>收起</V3GhostButton>
                      <V3PrimaryButton disabled={resinging || (needsLyrics && !manualLyrics.trim())} onClick={() => void handleForceResing()}>
                        <RefreshCw className={cn('h-3.5 w-3.5', resinging && 'animate-spin')} />
                        <span>{resinging ? '正在生成候选 B...' : '生成候选 B'}</span>
                      </V3PrimaryButton>
                    </div>
                  </div>
                )}
              </div>

              {/* Footer Action Bar */}
              <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-[#1e2331] pt-4">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setManualOpen((v) => !v)}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3 py-2 text-xs text-[#9aa4bd] hover:bg-[#1a1f2d] hover:text-white"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    <span>手动调整</span>
                  </button>
                  <button
                    type="button"
                    disabled={undoCount === 0}
                    onClick={() => void handleUndo()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3 py-2 text-xs text-[#9aa4bd] hover:bg-[#1a1f2d] hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
                  >
                    <Undo2 className="h-3.5 w-3.5" />
                    <span>撤销 ({undoCount})</span>
                  </button>
                </div>

                <div className="flex items-center gap-2.5">
                  <V3GhostButton
                    disabled={savingDecision}
                    onClick={() => void handleAdopt('A', true)}
                    className="px-4 py-2 text-xs"
                  >
                    保留 A
                  </V3GhostButton>
                  <V3PrimaryButton
                    disabled={!selectedPhrase.candidate_ready || savingDecision}
                    onClick={() => void handleAdopt('B', true)}
                    className="px-5 py-2 text-xs"
                  >
                    采用 B，下一句
                  </V3PrimaryButton>
                </div>
              </div>
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center py-12 text-xs text-[#7c859c]">
              请选择左侧乐句进行 A/B 对比
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
