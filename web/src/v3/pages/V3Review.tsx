import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import {
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  Edit3,
  History,
  Pause,
  Play,
  RefreshCw,
  Repeat,
  SlidersHorizontal,
  Undo2,
  Volume2,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import WaveSurfer from 'wavesurfer.js'
import { type V3AutoAttempt, type V3AutoAttemptHistory, type V3CoverRecord, type V3DiagnosticItem, V3ApiError, v3Api } from '../../api/v3'
import { ReviewLyrics, LyricRangePicker } from '../components/ReviewLyrics'
import { directLines, candidateLine, acceptedLine, type TakeText } from '../lib/reviewLyrics'
import { F0PhraseCanvas } from '../components/F0PhraseCanvas'
import { V3GhostButton, V3PrimaryButton, formatDuration } from '../components/ui'
import { cn } from '../lib/cn'
import { useV3Store } from '../store/useV3Store'

type ReviewBucket = 'needs_lyrics' | 'pending_listen' | 'kept_a' | 'adopted'
type BucketFilter = 'judgment' | ReviewBucket | 'all'

const ISSUE_LABELS: Record<string, { label: string; color: string }> = {
  harmony_bleed: { label: '和声残留', color: 'text-[#8691ff]' },
  octave_jump: { label: '音高跳变', color: 'text-[#fb7185]' },
  rvc_mumble: { label: '换声吞字', color: 'text-[#fbbf24]' },
  source_mumble: { label: '咬字模糊', color: 'text-[#fbbf24]' },
  inter_phrase_noise: { label: '句缘残响', color: 'text-[#94a3b8]' },
  model_new_spike: { label: '模型尖刺', color: 'text-[#fb7185]' },
  sustained_narrowband: { label: '窄带啸叫', color: 'text-[#fbbf24]' },
  monitor_feedback: { label: '监听回授', color: 'text-[#fb7185]' },
  dereverb_damaged: { label: '去混响损伤', color: 'text-[#fbbf24]' },
  manual_resing: { label: '手动重做', color: 'text-[#a5b4fc]' },
  clean: { label: '稳定', color: 'text-[#34d399]' },
}

const BUCKET_META: Record<ReviewBucket, { label: string; pillClass: string }> = {
  needs_lyrics: { label: '待补词', pillClass: 'border-[#fbbf24]/40 bg-[#fbbf24]/15 text-[#fbbf24]' },
  pending_listen: { label: '待试听', pillClass: 'border-[#8691ff]/40 bg-[#6370f8]/15 text-[#a5b4fc]' },
  kept_a: { label: '保留 A', pillClass: 'border-[#334155] bg-[#1e2433] text-[#94a3b8]' },
  adopted: { label: '已采用', pillClass: 'border-[#34d399]/40 bg-[#34d399]/15 text-[#34d399]' },
}

const ACTION_BADGE: Record<string, string> = {
  resing_f0: 'SoulX · F0',
  resing_midi: 'SoulX · MIDI',
  rvc_retry: 'RVC · 参数重试',
  clean_local: '局部清理',
  keep_direct: '直接换声',
}

const CONTEXT_PAD_SEC = 0.5

type CandidateTimingLike = {
  audition?: { start: number; end: number }
  start?: number
  end?: number
  bounded_edit?: boolean
  effective_boundary?: {
    edit_start_sec?: number
    edit_end_sec?: number
  }
}

export function resolveCandidatePlaybackWindow(
  phrase: { start: number; end: number },
  candidate?: CandidateTimingLike,
): { start: number; end: number; isBounded: boolean } {
  const isBounded = Boolean(candidate?.bounded_edit)
  const rawStart = isBounded
    ? (candidate?.audition?.start ?? candidate?.effective_boundary?.edit_start_sec ?? candidate?.start)
    : candidate?.start
  const rawEnd = isBounded
    ? (candidate?.audition?.end ?? candidate?.effective_boundary?.edit_end_sec ?? candidate?.end)
    : candidate?.end
  if (
    typeof rawStart === 'number' &&
    typeof rawEnd === 'number' &&
    Number.isFinite(rawStart) &&
    Number.isFinite(rawEnd) &&
    rawEnd > rawStart
  ) {
    return { start: rawStart, end: rawEnd, isBounded }
  }
  return { start: phrase.start, end: phrase.end, isBounded: false }
}

// The API normally supplies phrase_review_meta. Keep the fallback for older payloads.
function latestAttemptRejections(history?: V3AutoAttemptHistory): Map<string, string> {
  const reasons = new Map<string, string>()
  const visit = (pid: string, row: V3AutoAttempt) => {
    if (!pid || !row) return
    if (row.status === 'accepted' || row.accepted === true) reasons.delete(pid)
    else if (typeof row.rejection_reason === 'string' && row.rejection_reason.trim()) {
      reasons.set(pid, row.rejection_reason.trim())
    }
  }
  if (Array.isArray(history)) {
    for (const row of history) if (row) visit(row.phrase_id, row)
  } else if (history && typeof history === 'object') {
    for (const [pid, rows] of Object.entries(history)) {
      if (Array.isArray(rows)) for (const row of rows) visit(pid, row)
    }
  }
  return reasons
}

function committedLyrics(cover: V3CoverRecord, phraseId: string): string {
  const p = cover.score?.phrases?.find((p) => p.id === phraseId)
  const d = cover.diagnostics?.find((d) => d.phrase_id === phraseId)
  const raw = String(p?.new_lyrics || p?.orig_lyrics || d?.lyrics || '').trim()
  const confirmed = ['confirmed', 'provided'].includes(p?.lyrics_source || '')
  if (
    p?.lyrics_source === 'missing' ||
    (/^啦+$/.test(raw) && !confirmed) ||
    (p?.lyrics_confirmed === false && !confirmed)
  ) return ''
  return raw
}

export function V3Review() {
  const { coverId } = useParams<{ coverId?: string }>()
  const navigate = useNavigate()
  const { covers, upsertCover, offlineStatus } = useV3Store()

  const resolvedId = coverId || covers.find((c) => c.status === 'needs_review')?.id || covers[0]?.id || ''
  const [cover, setCover] = useState<V3CoverRecord | null>(null)
  const [loading, setLoading] = useState(false)
  const [peaks, setPeaks] = useState<number[]>([])
  const [durationSec, setDurationSec] = useState(0)

  // Q09: Default shows ONLY phrases needing user judgment (needs_lyrics + pending_listen)
  const [bucketFilter, setBucketFilter] = useState<BucketFilter>('judgment')
  const [selectedPhraseId, setSelectedPhraseId] = useState<string>('')
  const [activeSide, setActiveSide] = useState<'A' | 'B'>('B')
  const [loopPhrase, setLoopPhrase] = useState(true)
  const [monitorLoudnessMatch, setMonitorLoudnessMatch] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [audibleBKey, setAudibleBKey] = useState<string | null>(null)
  const [bPlaybackErrorKey, setBPlaybackErrorKey] = useState<string | null>(null)

  // Manual resing controls (incl. Q11 bounded in-phrase selection)
  const [manualOpen, setManualOpen] = useState(false)
  const [manualAction, setManualAction] = useState('resing_f0')
  const [manualLyrics, setManualLyrics] = useState('')
  const [boundedStart, setBoundedStart] = useState('')
  const [boundedEnd, setBoundedEnd] = useState('')
  const [preflightWarning, setPreflightWarning] = useState<string | null>(null)
  const [resinging, setResinging] = useState(false)
  const [savingDecision, setSavingDecision] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)

  // Dual synced audio elements + WaveSurfer timeline + lifecycle safety refs
  const waveContainerRef = useRef<HTMLDivElement | null>(null)
  const wsRef = useRef<WaveSurfer | null>(null)
  const audioARef = useRef<HTMLAudioElement | null>(null)
  const audioBRef = useRef<HTMLAudioElement | null>(null)
  const rafRef = useRef<number | null>(null)
  const lyricInputRef = useRef<HTMLInputElement | null>(null)
  const mountedRef = useRef(true)
  const resingSeqRef = useRef(0)
  const coverSeqRef = useRef(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const fetchCover = useCallback(async (id: string) => {
    if (!id) return
    const seq = ++coverSeqRef.current
    setLoading(true)
    try {
      const [covRes, pkRes] = await Promise.all([v3Api.getCover(id), v3Api.getPeaks(id, 'direct_a', 220)])
      if (!mountedRef.current || coverSeqRef.current !== seq) return
      setCover(covRes.cover)
      upsertCover(covRes.cover)
      setPeaks(pkRes.peaks || [])
      setDurationSec(pkRes.duration_sec || 0)
    } catch (err) {
      if (mountedRef.current && coverSeqRef.current === seq) setNotice(`加载精修任务失败：${String(err)}`)
    } finally {
      if (mountedRef.current && coverSeqRef.current === seq) setLoading(false)
    }
  }, [upsertCover])

  useEffect(() => {
    setCover(null)
    setCurrentTime(0)
    setPlaying(false)
    setManualOpen(false)
    setBoundedStart('')
    setBoundedEnd('')
    setAudibleBKey(null)
    if (resolvedId) void fetchCover(resolvedId)
    return () => { coverSeqRef.current++; resingSeqRef.current++ }
  }, [resolvedId, fetchCover])

  // Build unified list of phrases with Q09 review buckets, rejection reasons, and monitor-only gain hints
  const allPhrases = useMemo(() => {
    if (!cover) return []
    const diagsById = new Map<string, V3DiagnosticItem>()
    for (const d of cover.diagnostics || []) {
      diagsById.set(d.phrase_id, d)
    }
    const decisionsMap = cover.decisions?.phrases || {}
    const metaMap = cover.phrase_review_meta || {}
    const skippedMap = cover.artifacts?.refine_skipped_reasons || {}
    const latestHistReject = latestAttemptRejections(cover.artifacts?.auto_attempt_history)

    const computeFallbackBucket = (
      pid: string,
      flagged: boolean,
      unconfirmed: boolean,
      lyricsSource: string,
      lyricsConfirmed: boolean | null,
      suggestedAction: string,
      candidateReady: boolean,
    ): ReviewBucket => {
      const dec = decisionsMap[pid]
      if (dec?.choice === 'B') return 'adopted'
      if (dec?.choice === 'A') return 'kept_a'
      if (!flagged && !candidateReady) return 'kept_a'
      if (
        (unconfirmed && !candidateReady) ||
        (lyricsSource === 'asr' && !lyricsConfirmed && suggestedAction.startsWith('resing_') && !candidateReady)
      ) {
        return 'needs_lyrics'
      }
      return 'pending_listen'
    }

    const scorePhrases = cover.score?.phrases || []
    if (scorePhrases.length > 0) {
      return scorePhrases.map((p, idx) => {
        const d = diagsById.get(p.id)
        const m = metaMap[p.id]
        const raw = String(p.new_lyrics || p.orig_lyrics || d?.lyrics || '').trim()
        const lyricsSource = p.lyrics_source || ''
        const lyricsConfirmed = p.lyrics_confirmed ?? null
        const unconfirmed =
          lyricsSource === 'missing' ||
          (!raw && (Boolean(d?.flagged) || lyricsSource !== '')) ||
          (/^啦+$/.test(raw) && !['confirmed', 'provided'].includes(lyricsSource)) ||
          (lyricsConfirmed === false && !['confirmed', 'provided'].includes(lyricsSource))
        const candidate = cover.artifacts?.candidate_manifest?.[p.id]
        const blocked = unconfirmed && Boolean(candidate?.action?.startsWith('resing_'))
        const candidateReady = m ? m.candidate_playable : Boolean(candidate?.wav_path && !blocked)
        const suggestedAction = d?.suggested_action || 'keep_direct'
        const flagged = Boolean(d?.flagged)
        const bucket: ReviewBucket =
          m?.bucket ||
          computeFallbackBucket(p.id, flagged, unconfirmed, lyricsSource, lyricsConfirmed, suggestedAction, candidateReady)
        const rejectionReason =
          m?.rejection_reason ?? (skippedMap[p.id] || latestHistReject.get(p.id) || '')
        return {
          phrase_id: p.id,
          index: idx,
          start: Number(p.start || 0),
          end: Number(p.end || 0),
          lyrics: unconfirmed ? '' : raw,
          lyrics_source: lyricsSource,
          lyrics_language: p.lyrics_language || '',
          lyrics_confirmed: lyricsConfirmed,
          issue_type: d?.issue_type || 'clean',
          reason: d?.reason || '发音与音高稳定',
          severity: d?.severity || 'low',
          suggested_action: suggestedAction,
          flagged,
          candidate_ready: candidateReady,
          bucket,
          rejection_reason: rejectionReason,
          monitor_gain_b: typeof m?.monitor_gain_b === 'number' ? m.monitor_gain_b : 1.0,
          notes: p.notes || [],
        }
      })
    }
    return (cover.diagnostics || []).map((d, idx) => {
      const m = metaMap[d.phrase_id]
      const candidateReady = m
        ? m.candidate_playable
        : Boolean(cover.artifacts?.candidate_manifest?.[d.phrase_id]?.wav_path)
      const unconfirmed = !String(d.lyrics || '').trim() && Boolean(d.flagged)
      const bucket: ReviewBucket =
        m?.bucket ||
        computeFallbackBucket(d.phrase_id, Boolean(d.flagged), unconfirmed, '', null, d.suggested_action || 'keep_direct', candidateReady)
      return {
        ...d,
        index: idx,
        lyrics_source: '',
        lyrics_language: '',
        lyrics_confirmed: null as boolean | null,
        candidate_ready: candidateReady,
        bucket,
        rejection_reason: m?.rejection_reason ?? (skippedMap[d.phrase_id] || latestHistReject.get(d.phrase_id) || ''),
        monitor_gain_b: typeof m?.monitor_gain_b === 'number' ? m.monitor_gain_b : 1.0,
        notes: [],
      }
    })
  }, [cover])

  const bucketCounts = useMemo(() => {
    const counts: Record<ReviewBucket, number> = {
      needs_lyrics: 0,
      pending_listen: 0,
      kept_a: 0,
      adopted: 0,
    }
    for (const p of allPhrases) counts[p.bucket] += 1
    return counts
  }, [allPhrases])

  const judgmentPhrases = useMemo(
    () => allPhrases.filter((p) => p.bucket === 'needs_lyrics' || p.bucket === 'pending_listen'),
    [allPhrases],
  )
  const flaggedPhrases = useMemo(() => allPhrases.filter((p) => p.flagged), [allPhrases])

  const visibleList = useMemo(() => {
    if (bucketFilter === 'all') return allPhrases
    if (bucketFilter === 'judgment') return judgmentPhrases
    return allPhrases.filter((p) => p.bucket === bucketFilter)
  }, [allPhrases, judgmentPhrases, bucketFilter])

  const selectedPhrase =
    allPhrases.find((p) => p.phrase_id === selectedPhraseId) ??
    visibleList[0] ??
    judgmentPhrases[0] ??
    allPhrases[0] ??
    null

  const candMeta = selectedPhrase ? cover?.artifacts?.candidate_manifest?.[selectedPhrase.phrase_id] : undefined
  const previewTakeId = selectedPhrase
    ? cover?.artifacts?.preview_takes?.[selectedPhrase.phrase_id] || candMeta?.take_id || ''
    : ''
  const activeCandTake = selectedPhrase
    ? (previewTakeId ? cover?.artifacts?.candidate_takes?.[selectedPhrase.phrase_id]?.[previewTakeId] : undefined) || candMeta
    : undefined
  const candidateWindow = useMemo(
    () => (selectedPhrase ? resolveCandidatePlaybackWindow(selectedPhrase, activeCandTake) : null),
    [selectedPhrase, activeCandTake],
  )
  const currentBKey = selectedPhrase
    ? `${cover?.id || ''}_${selectedPhrase.phrase_id}_${previewTakeId || candMeta?.cache_key || ''}`
    : ''
  const bHasPlaybackError = Boolean(bPlaybackErrorKey && bPlaybackErrorKey === currentBKey)
  const canAdoptB = Boolean(selectedPhrase?.candidate_ready && !bHasPlaybackError)

  const songLines = useMemo(() => cover ? directLines(cover) : [], [cover])
  const baseLine = useMemo(() => songLines.find(l=>l.id === selectedPhrase?.phrase_id), [songLines,selectedPhrase?.phrase_id])
  const lyricTake = activeCandTake && (!previewTakeId || activeCandTake.take_id === previewTakeId)
    ? activeCandTake as TakeText : undefined
  const previewLine = useMemo(() => baseLine && selectedPhrase?.candidate_ready ? candidateLine(baseLine, lyricTake) : null,
    [baseLine, lyricTake, selectedPhrase?.candidate_ready])
  const adoptedLine = useMemo(() => cover && selectedPhrase ? acceptedLine(cover,selectedPhrase.phrase_id,baseLine) : undefined,
    [cover,selectedPhrase?.phrase_id,baseLine])
  const inWindow = !!candidateWindow && currentTime >= candidateWindow.start && currentTime < candidateWindow.end
  // While playing, transport selection isn't evidence of audibility: B may still be buffering, stalled, or past its clip.
  const showBAtPlayhead = activeSide === 'B' && canAdoptB && inWindow && (!playing || audibleBKey === currentBKey)
  const chartLine = showBAtPlayhead ? previewLine : baseLine

  useEffect(() => {
    if (selectedPhrase && selectedPhrase.phrase_id !== selectedPhraseId) {
      setSelectedPhraseId(selectedPhrase.phrase_id)
      setManualLyrics(selectedPhrase.lyrics)
      setActiveSide(selectedPhrase.candidate_ready ? 'B' : 'A')
    }
  }, [selectedPhrase, selectedPhraseId])

  // Clear stale playback error whenever phrase or take changes, and make sure A is never left muted on switch
  useEffect(() => {
    const a = audioARef.current
    const b = audioBRef.current
    setAudibleBKey(null)
    if (b) {
      b.muted = true
      if (!b.paused) b.pause()
    }
    if (a) a.muted = false
  }, [currentBKey])

  // Q09: Monitoring-only A/B loudness matching (adjusts HTMLAudioElement.volume ONLY, never mutates exported audio!)
  useEffect(() => {
    const a = audioARef.current
    const b = audioBRef.current
    const rawGainB = selectedPhrase?.monitor_gain_b ?? 1.0
    if (!monitorLoudnessMatch || !selectedPhrase?.candidate_ready || !Number.isFinite(rawGainB) || rawGainB <= 0) {
      if (a) a.volume = 1.0
      if (b) b.volume = 1.0
      return
    }
    let volA = 1.0
    let volB = 1.0
    if (rawGainB <= 1.0) {
      volA = 1.0
      volB = Math.max(0.25, Math.min(1.0, rawGainB))
    } else {
      volA = Math.max(0.25, Math.min(1.0, 1.0 / rawGainB))
      volB = 1.0
    }
    if (a) a.volume = volA
    if (b) b.volume = volB
  }, [monitorLoudnessMatch, selectedPhrase?.candidate_ready, selectedPhrase?.monitor_gain_b, currentBKey])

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

  const fallbackToA = useCallback((b: HTMLAudioElement, reason?: string, markUnplayable = true) => {
    if (audioBRef.current !== b) return
    if (audioARef.current) audioARef.current.muted = false
    b.muted = true
    b.pause()
    setAudibleBKey(null)
    setActiveSide('A')
    if (markUnplayable && currentBKey) {
      setBPlaybackErrorKey(currentBKey)
    }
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
  }, [cover, selectedPhrase, currentBKey])

  const syncAudioBPosition = useCallback(
    (timelineSec: number) => {
      const a = audioARef.current
      const b = audioBRef.current
      if (!a) return
      const hasCand = Boolean(canAdoptB)
      const inPhrase =
        candidateWindow != null &&
        timelineSec >= candidateWindow.start &&
        timelineSec < candidateWindow.end

      if (activeSide === 'B' && hasCand && b && inPhrase && candidateWindow != null) {
        const localT = Math.max(0, timelineSec - candidateWindow.start)
        if (b.error) {
          fallbackToA(b, `候选 B 媒体解码失败（code=${b.error.code}），已切回 A。`, true)
          return
        }
        if (b.readyState < 1 || (Number.isFinite(b.duration) && localT >= b.duration)) {
          a.muted = false
          b.muted = true
          setAudibleBKey(null)
          return
        }
        if (!b.seeking && Math.abs(b.currentTime - localT) > 0.08) b.currentTime = localT
        // Keep A audible until B has buffered data and is actually playing.
        const ready = !a.paused && !b.paused && !b.seeking && !b.ended && b.readyState >= 3
        a.muted = ready
        b.muted = !ready
        setAudibleBKey(ready ? currentBKey : null)
        if (!a.paused && b.paused && !b.seeking && b.readyState >= 3) {
          void b.play().catch((err) => {
            if (err?.name !== 'AbortError') fallbackToA(b, `候选 B 播放启动失败：${String(err)}`, true)
          })
        }
      } else {
        a.muted = false
        setAudibleBKey(null)
        if (b) {
          b.muted = true
          if (!b.paused) b.pause()
        }
      }
    },
    [activeSide, candidateWindow, canAdoptB, fallbackToA, currentBKey],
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

  const seekSongLine = useCallback((sec: number) => {
    // Clicking a transcript changes the listening position, never the draft being edited.
    setLoopPhrase(false)
    seekTo(sec)
  }, [seekTo])

  const wholeSong = () => {
    setLoopPhrase(false)
    const a = audioARef.current
    if (a?.paused) void a.play().then(() => setPlaying(true)).catch(() => setNotice('无法开始试听，请检查音频设备或来源。'))
  }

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
    // Always restore A unmuted and pause old B before switching phrases so rapid switching never leaves silence
    const b = audioBRef.current
    if (b) {
      b.muted = true
      if (!b.paused) b.pause()
    }
    if (audioARef.current) audioARef.current.muted = false

    const ph = allPhrases.find((p) => p.phrase_id === phraseId)
    setSelectedPhraseId(phraseId)
    setBoundedStart('')
    setBoundedEnd('')
    setManualOpen(false)
    setPreflightWarning(null)
    if (ph) {
      setManualLyrics(ph.lyrics)
      setActiveSide(ph.candidate_ready ? 'B' : 'A')
      seekTo(Math.max(0, ph.start - CONTEXT_PAD_SEC))
    }
  }

  const handleApiError = useCallback(
    (prefix: string, err: unknown) => {
      if (err instanceof V3ApiError && err.status === 409 && cover?.id) {
        setNotice(`${prefix}：检测到其他窗口已修改该任务（409 冲突），已自动刷新最新状态，请确认后再操作。`)
        void fetchCover(cover.id)
        return
      }
      setNotice(`${prefix}：${err instanceof Error ? err.message : String(err)}`)
    },
    [cover?.id, fetchCover],
  )

  const handleAdopt = useCallback(
    async (choice: 'A' | 'B', advanceNext: boolean) => {
      if (!cover || !selectedPhrase || savingDecision) return
      if (choice === 'B' && !canAdoptB) {
        setActiveSide('A')
        setNotice('当前候选 B 无法播放或未就绪，已阻止采用。请保留 A 或重新生成。')
        return
      }
      setSavingDecision(true)
      setNotice(null)
      try {
        const res = await v3Api.setDecision(cover.id, {
          phrase_id: selectedPhrase.phrase_id,
          choice,
          take_id: choice === 'B' ? previewTakeId || undefined : null,
          expected_version: cover.version,
        })
        if (!mountedRef.current) return
        setCover(res.cover)
        upsertCover(res.cover)
        setActiveSide(choice)
        setManualLyrics(committedLyrics(res.cover, selectedPhrase.phrase_id))
        setBoundedStart('')
        setBoundedEnd('')
        setPreflightWarning(null)
        if (advanceNext && visibleList.length > 1) {
          const curIdx = visibleList.findIndex((p) => p.phrase_id === selectedPhrase.phrase_id)
          const next = visibleList[(curIdx + 1) % visibleList.length]
          if (next && next.phrase_id !== selectedPhrase.phrase_id) {
            setSelectedPhraseId(next.phrase_id)
            setManualLyrics(next.lyrics)
            setActiveSide(next.candidate_ready ? 'B' : 'A')
            seekTo(Math.max(0, next.start - CONTEXT_PAD_SEC))
          }
        }
      } catch (err) {
        if (mountedRef.current) handleApiError('保存选择失败', err)
      } finally {
        if (mountedRef.current) setSavingDecision(false)
      }
    },
    [cover, selectedPhrase, savingDecision, canAdoptB, previewTakeId, upsertCover, visibleList, seekTo, handleApiError],
  )

  const handleUndo = useCallback(async () => {
    if (!cover) return
    try {
      const res = await v3Api.undoDecision(cover.id, cover.version)
      if (!mountedRef.current) return
      setCover(res.cover)
      upsertCover(res.cover)
      if (res.undone) {
        const choice = selectedPhrase && res.cover.decisions?.phrases?.[selectedPhrase.phrase_id]?.choice
        setActiveSide(choice || 'A')
        if (selectedPhrase) setManualLyrics(committedLyrics(res.cover, selectedPhrase.phrase_id))
        setBoundedStart('')
        setBoundedEnd('')
        setPreflightWarning(null)
        setNotice('已撤销上一次 A/B 选择')
      }
    } catch (err) {
      if (mountedRef.current) handleApiError('撤销失败', err)
    }
  }, [cover, selectedPhrase, upsertCover, handleApiError])

  const executeResing = useCallback(
    async (action: string, lyricsOverride?: string) => {
      if (!cover || !selectedPhrase || resinging) return
      const reqSeq = ++resingSeqRef.current
      const reqPhraseId = selectedPhrase.phrase_id
      const requiresLyrics = action.startsWith('resing_')
      const targetLyrics = (lyricsOverride ?? manualLyrics).trim()
      if (requiresLyrics && !targetLyrics) {
        setManualAction(action)
        setManualOpen(true)
        setNotice('该模式需要先填写本句歌词，补词后再生成候选 B。')
        setTimeout(() => lyricInputRef.current?.focus(), 0)
        return
      }
      setResinging(true)
      setNotice(null)
      setPreflightWarning(null)
      try {
        const parsedStart = boundedStart.trim() !== '' ? Number(boundedStart) : undefined
        const parsedEnd = boundedEnd.trim() !== '' ? Number(boundedEnd) : undefined
        const hasBounded = Number.isFinite(parsedStart) || Number.isFinite(parsedEnd)
        const changedLyrics =
          requiresLyrics && (hasBounded || targetLyrics !== selectedPhrase.lyrics.trim()) ? targetLyrics : undefined
        if (changedLyrics) {
          const pf = await v3Api.preflightLyrics(cover.id, {
            phrase_id: reqPhraseId,
            new_lyrics: changedLyrics,
            ...(Number.isFinite(parsedStart) ? { edit_start: parsedStart } : {}),
            ...(Number.isFinite(parsedEnd) ? { edit_end: parsedEnd } : {}),
          })
          if (!mountedRef.current || resingSeqRef.current !== reqSeq) return
          if (!pf.ok) {
            setManualOpen(true)
            setPreflightWarning(pf.warning || `最多容纳 ${pf.max_capacity} 字，请调整歌词或时长范围`)
            setNotice(`改词未完成：${pf.warning || '字数超出本句可容纳范围'}`)
            return
          }
        }
        const res = await v3Api.resingPhrase(cover.id, {
          phrase_id: reqPhraseId,
          action,
          new_lyrics: changedLyrics,
          ...(Number.isFinite(parsedStart) ? { edit_start: parsedStart } : {}),
          ...(Number.isFinite(parsedEnd) ? { edit_end: parsedEnd } : {}),
          expected_version: cover.version,
        })
        if (!mountedRef.current || resingSeqRef.current !== reqSeq) return
        setCover(res.cover)
        upsertCover(res.cover)
        setBPlaybackErrorKey(null)
        setActiveSide('B')
        setManualLyrics(committedLyrics(res.cover, reqPhraseId))
        setManualOpen(false)
        setBoundedStart('')
        setBoundedEnd('')
        setPreflightWarning(null)
        setNotice(`已为该句生成新候选 B（${ACTION_BADGE[action] || action}），原直出 A 保持只读`)
      } catch (err) {
        if (!mountedRef.current || resingSeqRef.current !== reqSeq) return
        if (!(['rvc_retry', 'clean_local'].includes(action) &&
              err instanceof V3ApiError && err.code === 'accepted_pre_rvc_guide_unavailable')) {
          setActiveSide('A')
        }
        handleApiError('单句重做失败', err)
      } finally {
        if (mountedRef.current && resingSeqRef.current === reqSeq) setResinging(false)
      }
    },
    [cover, selectedPhrase, resinging, manualLyrics, boundedStart, boundedEnd, upsertCover, handleApiError],
  )

  const needsLyrics = manualAction.startsWith('resing_')
  const handleForceResing = () => void executeResing(manualAction, manualLyrics)

  const openLyricEditor = () => {
    if (!manualAction.startsWith('resing_')) setManualAction('resing_f0')
    setManualLyrics(cover && selectedPhrase ? committedLyrics(cover, selectedPhrase.phrase_id) : '')
    setBoundedStart('')
    setBoundedEnd('')
    setPreflightWarning(null)
    setManualOpen(true)
    setTimeout(() => lyricInputRef.current?.focus(), 0)
  }

  const handleExport = async () => {
    if (!cover || exporting) return
    setExporting(true)
    setNotice(null)
    try {
      const res = await v3Api.exportCover(cover.id, { export_mode: 'vocal_pcm', expected_version: cover.version })
      if (!mountedRef.current) return
      setCover(res.cover)
      upsertCover(res.cover)
      setNotice(`已导出新版本 v${res.export.version}（替换 ${res.export.replaced_phrases.length} 句），原始 A 可随时回退`)
      window.open(v3Api.downloadUrl(cover.id, res.export.version), '_blank')
    } catch (err) {
      if (mountedRef.current) handleApiError('导出失败', err)
    } finally {
      if (mountedRef.current) setExporting(false)
    }
  }

  const handleRollback = async (version: number) => {
    if (!cover) return
    try {
      const res = await v3Api.exportCover(cover.id, { rollback_version: version, expected_version: cover.version })
      if (!mountedRef.current) return
      setCover(res.cover)
      upsertCover(res.cover)
      setNotice(`已回退当前导出版本至 v${version}`)
    } catch (err) {
      if (mountedRef.current) handleApiError('回退失败', err)
    }
  }

  // Global keyboard shortcuts (Space / A / B / Enter / Ctrl+Z) — STRICTLY disabled in text inputs & IME!
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.isComposing) return
      const el = e.target as HTMLElement | null
      if (
        el &&
        (el.tagName === 'INPUT' ||
          el.tagName === 'TEXTAREA' ||
          el.tagName === 'SELECT' ||
          el.isContentEditable || el.closest('[data-lyrics-controls]') ||
          ((e.code === 'Space' || e.key === 'Enter') && !!el.closest('button,a,summary')))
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
        if (canAdoptB) setActiveSide('B')
      } else if (e.key === 'Enter') {
        e.preventDefault()
        const choice: 'A' | 'B' = activeSide === 'B' && canAdoptB ? 'B' : 'A'
        void handleAdopt(choice, true)
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        void handleUndo()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [togglePlay, canAdoptB, activeSide, handleAdopt, handleUndo])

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
  const activeExportVer = cover?.active_export_version ?? null
  const cleanCount = Math.max(0, allPhrases.length - flaggedPhrases.length)
  const adoptedDecision = selectedPhrase ? decisionsMap[selectedPhrase.phrase_id] : undefined
  const hasUnadoptedPreview = Boolean(
    adoptedDecision?.choice === 'B' &&
      adoptedDecision?.take_id &&
      previewTakeId &&
      adoptedDecision.take_id !== previewTakeId,
  )

  return (
    <div className="space-y-5">
      {/* Hidden synced audio players (Range 206 streaming) */}
      {cover?.playable_a && (
        <audio
          ref={audioARef}
          src={v3Api.audioUrl(cover.id, 'direct_a')}
          preload="metadata"
          onTimeUpdate={e => setCurrentTime(e.currentTarget.currentTime)}
          onEnded={() => { setPlaying(false);setAudibleBKey(null) }}
          className="hidden"
        />
      )}
      {cover && selectedPhrase?.candidate_ready && (
        <audio
          key={currentBKey}
          ref={audioBRef}
          data-take-id={previewTakeId || candMeta?.cache_key || ''}
          src={v3Api.audioUrl(cover.id, 'candidate', selectedPhrase.phrase_id, previewTakeId || undefined)}
          onError={(e) => fallbackToA(e.currentTarget, '候选 B 音频请求或解码失败，已切回 A 且禁止采用该版本。', true)}
          onStalled={() => {
            setAudibleBKey(null)
            if (audioARef.current) audioARef.current.muted = false
            if (audioBRef.current) audioBRef.current.muted = true
            setNotice('候选 B 缓冲卡顿，已临时切回 A 保证连续播放。')
          }}
          onWaiting={() => {
            setAudibleBKey(null)
            if (audioARef.current) audioARef.current.muted = false
            if (audioBRef.current) audioBRef.current.muted = true
          }}
          onEnded={() => {
            setAudibleBKey(null)
            if (audioARef.current) audioARef.current.muted = false
            if (audioBRef.current) audioBRef.current.muted = true
          }}
          preload="auto"
          className="hidden"
        />
      )}

      {/* Top Song Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3.5">
          <Link
            to="/queue"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#232838] bg-[#14171f] text-[#9aa4bd] hover:text-white"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <h1 className="m-0 truncate text-[22px] font-semibold tracking-tight text-white">
                {cover?.title || (loading ? '加载中...' : '精修台')}
              </h1>
              <span className="shrink-0 text-xs text-[#8b94ab]">
                {cover?.model_name || '默认模型'} · {formatDuration(durationSec)}
              </span>
              <span className="shrink-0 rounded-md border border-[#242b3e] bg-[#121621] px-2 py-0.5 text-[11px] text-[#9aa4bd]">
                {activeExportVer ? `当前导出：v${activeExportVer}` : '当前导出：直出 A'}
              </span>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {exportVersions.length > 0 && (
            <DropdownMenu.Root>
              <DropdownMenu.Trigger asChild>
                <button
                  type="button"
                  className="v3-ghost-btn inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium"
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
        <div className="break-words rounded-xl border border-[#6370f8]/35 bg-[#6370f8]/10 px-4 py-2.5 text-xs text-[#c7ccff]">
          {notice}
        </div>
      )}

      {/* Full-Song Waveform Timeline Card */}
      <section className="v3-card p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={togglePlay}
              disabled={!cover?.playable_a}
              className="flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-full bg-white text-[#0e1015] shadow transition-transform active:scale-95 disabled:opacity-40"
            >
              {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
            </button>
            <span className="text-sm font-medium text-white">翻唱结果</span>
            <span className="text-xs tabular-nums text-[#8b94ab]">
              {formatDuration(currentTime)} / {formatDuration(durationSec)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-[#9aa4bd]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#fbbf24]" />
              待补词 {bucketCounts.needs_lyrics}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#8691ff]" />
              待试听 {bucketCounts.pending_listen}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#34d399]" />
              已采用 {bucketCounts.adopted}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#64748b]" />
              无需修复 {cleanCount}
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
                        : p.bucket === 'adopted'
                          ? 'border-[#34d399] bg-[#34d399]/18'
                          : 'border-[#f59e0b] bg-[#f59e0b]/18',
                    )}
                  />
                )
              })}
            </div>
          )}
        </div>
        {cover && <ReviewLyrics key={cover.id} cover={cover} offline={offlineStatus?.offline_mode ?? true}
          lines={songLines} duration={durationSec} time={currentTime} overlay={showBAtPlayhead ? previewLine : null} side={showBAtPlayhead?'B':'A'}
          playing={playing} playable={!!cover.playable_a} loop={loopPhrase} onWholeSong={wholeSong}
          onSeek={seekSongLine} onUpdated={updated=>{setCover(updated);upsertCover(updated);setNotice('已更新本地歌词对齐，换声音频未更改。')}}
          onError={err=>handleApiError('歌词对齐失败',err)}/>}
      </section>

      {/* Bottom Two-Column A/B Review Workspace */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[310px_minmax(0,1fr)]">
        {/* Left: Categorized Phrases Switcher (Default: Needs User Judgment Only) */}
        <aside className="v3-card flex min-w-0 flex-col justify-between p-4">
          <div className="min-w-0">
            <div className="mb-2.5 flex items-center justify-between px-1">
              <span className="text-sm font-semibold text-white">
                {bucketFilter === 'judgment'
                  ? '需判断乐句'
                  : bucketFilter === 'all'
                    ? '全部乐句'
                    : BUCKET_META[bucketFilter].label}
              </span>
              <span className="text-xs text-[#7c859c]">{visibleList.length} 句</span>
            </div>

            {/* Q09 Category Filter Pills: 需判断 / 待补词 / 待试听 / 保留 A / 已采用 */}
            <div className="mb-3 flex flex-wrap gap-1.5">
              {(
                [
                  { key: 'judgment', label: `需判断 (${judgmentPhrases.length})` },
                  { key: 'needs_lyrics', label: `待补词 (${bucketCounts.needs_lyrics})` },
                  { key: 'pending_listen', label: `待试听 (${bucketCounts.pending_listen})` },
                  { key: 'kept_a', label: `保留 A (${bucketCounts.kept_a})` },
                  { key: 'adopted', label: `已采用 (${bucketCounts.adopted})` },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.key}
                  type="button"
                  onClick={() => setBucketFilter(tab.key)}
                  className={cn(
                    'cursor-pointer rounded-lg border px-2 py-1 text-[11px] font-medium transition-colors',
                    bucketFilter === tab.key
                      ? 'border-[#6370f8]/70 bg-[#6370f8]/20 text-white'
                      : 'border-[#232838] bg-[#10131a] text-[#8b94ab] hover:text-white',
                  )}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="max-h-[340px] space-y-2 overflow-y-auto pr-1">
              {visibleList.length === 0 ? (
                <div className="rounded-xl border border-[#1f2433] bg-[#10131a] p-4 text-center text-xs text-[#7c859c]">
                  {bucketFilter === 'judgment'
                    ? '当前没有需要你判断的乐句，可直接导出或切换分类查看全部。'
                    : '当前分类下暂无乐句'}
                </div>
              ) : (
                visibleList.map((ph) => {
                  const isSel = selectedPhrase?.phrase_id === ph.phrase_id
                  const issueMeta = ISSUE_LABELS[ph.issue_type] || ISSUE_LABELS.clean
                  const bMeta = BUCKET_META[ph.bucket]
                  const dec = decisionsMap[ph.phrase_id]
                  return (
                    <button
                      key={ph.phrase_id}
                      type="button"
                      onClick={() => handleSelectPhrase(ph.phrase_id)}
                      className={cn(
                        'w-full cursor-pointer rounded-xl border p-3 text-left transition-colors duration-150',
                        isSel
                          ? 'border-[#6370f8]/65 bg-[#6370f8]/14'
                          : 'border-[#1f2433] bg-[#10131a] hover:border-[#2e364d]',
                      )}
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="shrink-0 tabular-nums text-[#8b94ab]">
                          {formatDuration(ph.start)} – {formatDuration(ph.end)}
                        </span>
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span className={cn('truncate font-medium', issueMeta.color)}>{issueMeta.label}</span>
                          <span className={cn('shrink-0 rounded border px-1.5 py-0.2 text-[10px]', bMeta.pillClass)}>
                            {bMeta.label}
                          </span>
                        </div>
                      </div>
                      <div className="mt-1.5 truncate text-sm font-medium text-white">
                        {ph.lyrics || `（待补词）乐句 ${ph.index + 1}`}
                      </div>
                      {ph.rejection_reason && (
                        <div className="mt-1 truncate text-[11px] leading-4 text-[#fbbf24]">
                          {ph.rejection_reason}
                        </div>
                      )}
                      {dec && (
                        <div className="mt-1 text-[11px] text-[#34d399]">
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
              onClick={() => setBucketFilter((v) => (v === 'all' ? 'judgment' : 'all'))}
              className="flex w-full cursor-pointer items-center justify-between rounded-lg px-2 py-2 text-xs text-[#9aa4bd] hover:bg-[#1a1f2d] hover:text-white"
            >
              <span>
                {bucketFilter === 'all' ? `仅看需判断 · ${judgmentPhrases.length}` : `查看全部乐句 · ${allPhrases.length}`}
              </span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
            <p className="mt-2 mb-0 px-2 text-[11px] leading-4 text-[#64748b]">
              未确认的乐句默认保留 A。快捷键（输入歌词时自动停用）：空格播放 · A/B 切换 · 回车采用 · Ctrl+Z 撤销
            </p>
          </div>
        </aside>

        {/* Right: Phrase Comparison Panel */}
        <section className="v3-card flex min-w-0 flex-col justify-between p-4 sm:p-5">
          {selectedPhrase ? (
            <>
              <div className="min-w-0">
                {/* Header + Category + Action Pill + A/B Segmented Switch */}
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
                  <div className="flex min-w-0 flex-wrap items-center gap-2">
                    <h2 className="m-0 text-base font-semibold text-white">乐句对比</h2>
                    <span
                      className={cn(
                        'rounded-md border px-2 py-0.5 text-[11px] font-medium',
                        BUCKET_META[selectedPhrase.bucket].pillClass,
                      )}
                    >
                      {BUCKET_META[selectedPhrase.bucket].label}
                    </span>
                    <span className="rounded-lg border border-[#2a3146] bg-[#171b26] px-2.5 py-0.5 text-xs text-[#9aa4bd]">
                      推荐：{ACTION_BADGE[candMeta?.action || selectedPhrase.suggested_action] || '直接换声'}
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

                  <div className="inline-flex shrink-0 rounded-xl border border-[#24293a] bg-[#0f1219] p-1">
                    <button
                      type="button"
                      onClick={() => setActiveSide('A')}
                      className={cn(
                        'cursor-pointer rounded-lg px-3.5 py-1.5 text-xs font-medium transition-colors',
                        activeSide === 'A'
                          ? 'bg-[#2a3042] text-white shadow-xs'
                          : 'text-[#8b94ab] hover:text-white',
                      )}
                    >
                      A 直接换声
                    </button>
                    <button
                      type="button"
                      disabled={!canAdoptB}
                      onClick={() => setActiveSide('B')}
                      className={cn(
                        'cursor-pointer rounded-lg px-3.5 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40',
                        activeSide === 'B'
                          ? 'bg-[#2a3042] text-white shadow-xs'
                          : 'text-[#8b94ab] hover:text-white',
                      )}
                    >
                      B 精修换声
                    </button>
                  </div>
                </div>

                {/* Phrase Lyrics + Diagnostic Reason + Rejection Reason */}
                <div className="mb-3 space-y-1.5 rounded-xl border border-[#1f2433] bg-[#10131a] p-3">
                  <div className="break-words text-sm font-medium text-white">
                    <span data-testid="phrase-direct-lyrics">A 原词{baseLine?.phrase?.lyrics_confirmed === false && baseLine.text ? '（建议待核）' : ''}：{baseLine?.text || '未确认'}</span>
                    {previewLine && <span className="block text-xs text-[#adb3df]" data-testid="phrase-candidate-lyrics">候选 B：{previewLine.text || '未确认'}</span>}
                    <span className="block text-xs text-[#9ba5bb]" data-testid="phrase-adopted-lyrics">当前采用（{adoptedDecision?.choice || 'A'}）：{adoptedLine?.text || '未确认'}</span>
                  </div>
                  <div className="break-words text-xs text-[#8b94ab]">
                    诊断原因：{selectedPhrase.reason}
                  </div>
                  {selectedPhrase.rejection_reason && (
                    <div className="break-words text-xs leading-5 text-[#fbbf24]">
                      拒收 / 跳过说明：{selectedPhrase.rejection_reason}
                    </div>
                  )}
                  {!selectedPhrase.lyrics && baseLine?.text && (
                    <button type="button" className="text-xs font-medium text-[#b1bbff] underline" onClick={()=>{
                      openLyricEditor();setManualLyrics(baseLine.text)
                    }}>将建议词填入草稿</button>
                  )}
                  {!selectedPhrase.lyrics && !selectedPhrase.rejection_reason && (
                    <div className="text-xs leading-5 text-[#fbbf24]">
                      未识别到可信歌词。请点击下方「补词」填入本句歌词，或选择「仅重跑 RVC」。
                    </div>
                  )}
                </div>

                {hasUnadoptedPreview && (
                  <div className="mb-3 break-words rounded-lg border border-[#6370f8]/30 bg-[#6370f8]/10 px-3 py-2 text-xs leading-5 text-[#9aa5ff]">
                    当前试听的是新生成的候选 B（未采用），导出仍将使用此前已采用的版本；点击「采用 B」后才会切换导出版本。
                  </div>
                )}

                {bHasPlaybackError && (
                  <div className="mb-3 break-words rounded-lg border border-[#fb7185]/35 bg-[#fb7185]/10 px-3 py-2 text-xs leading-5 text-[#fda4af]">
                    候选 B 播放异常，已切回 A 且禁止采用该候选。请保留 A 或重新生成。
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
                  notes={chartLine?.editableWords.length ? chartLine.phrase?.notes || [] : []}
                  activeSide={showBAtPlayhead ? 'B' : 'A'}
                  onSeek={seekTo}
                />

                {/* Phrase Playback Controls + Monitoring-Only Loudness Match + Legend */}
                <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={togglePlay}
                      className="flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full bg-white text-[#0e1015] shadow transition-transform active:scale-95"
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
                      <span>循环本句（±0.5s）</span>
                    </button>
                    <button
                      type="button"
                      title="仅调整试听播放增益用于公平对比 A/B，绝不修改导出文件电平"
                      onClick={() => setMonitorLoudnessMatch((v) => !v)}
                      className={cn(
                        'inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs transition-colors',
                        monitorLoudnessMatch
                          ? 'bg-[#34d399]/15 text-[#6ee7b7]'
                          : 'text-[#7c859c] hover:text-white',
                      )}
                    >
                      <Volume2 className="h-3.5 w-3.5" />
                      <span>监听等响度（仅试听）</span>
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

                {/* Q09 Quick Repair Action Bar: 补词 / 仅重跑 RVC / F0 / MIDI */}
                <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[#1e2331] pt-3">
                  <button
                    type="button"
                    onClick={openLyricEditor}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#2a3146] bg-[#141822] px-2.5 py-1.5 text-xs text-[#cbd5e1] hover:border-[#6370f8]/60 hover:text-white"
                  >
                    <Edit3 className="h-3.5 w-3.5" />
                    <span>{selectedPhrase.lyrics ? '改词' : '补词'}</span>
                  </button>
                  <button
                    type="button"
                    disabled={resinging}
                    onClick={() => void executeResing('rvc_retry')}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#2a3146] bg-[#141822] px-2.5 py-1.5 text-xs text-[#cbd5e1] hover:border-[#6370f8]/60 hover:text-white disabled:opacity-45"
                  >
                    <RefreshCw className={cn('h-3 w-3', resinging && 'animate-spin')} />
                    <span>仅重跑 RVC</span>
                  </button>
                  <button
                    type="button"
                    disabled={resinging}
                    onClick={() => void executeResing('resing_f0')}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#2a3146] bg-[#141822] px-2.5 py-1.5 text-xs text-[#cbd5e1] hover:border-[#6370f8]/60 hover:text-white disabled:opacity-45"
                  >
                    <span>F0 重唱</span>
                  </button>
                  <button
                    type="button"
                    disabled={resinging}
                    onClick={() => void executeResing('resing_midi')}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#2a3146] bg-[#141822] px-2.5 py-1.5 text-xs text-[#cbd5e1] hover:border-[#6370f8]/60 hover:text-white disabled:opacity-45"
                  >
                    <span>MIDI 重唱</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setManualOpen((v) => !v)}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[#8b94ab] hover:bg-[#1a1f2d] hover:text-white"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    <span>{manualOpen ? '收起调整' : '更多参数'}</span>
                  </button>
                </div>

                {/* Collapsible Manual Resing Panel (Supports Same-Lyric Force Resing!) */}
                {manualOpen && (
                  <div className="mt-3 space-y-3 rounded-xl border border-[#242b3e] bg-[#10131a] p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-medium text-white">
                        手动重做本句（可补词/改词或保持原词强制重唱，绝不覆盖直出 A）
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
                    {needsLyrics && <LyricRangePicker key={selectedPhrase.phrase_id + '_' + (cover?.version || 0)} words={adoptedLine?.editableWords || []}
                      start={boundedStart} end={boundedEnd} onPick={({start,end,text})=>{
                        setBoundedStart(String(start)); setBoundedEnd(String(end)); setManualLyrics(text)
                        setPreflightWarning(null); seekTo(start)
                      }}/>}
                    <input
                      aria-label="要重唱的歌词"
                      ref={lyricInputRef}
                      type="text"
                      disabled={!needsLyrics}
                      value={manualLyrics}
                      onChange={(e) => {
                        setManualLyrics(e.target.value)
                        if (preflightWarning) setPreflightWarning(null)
                      }}
                      placeholder={needsLyrics ? '请输入本句或限定选区歌词' : '此模式沿用原人声，不改词'}
                      className="w-full rounded-lg border border-[#252c3f] bg-[#161a24] px-3 py-2 text-xs text-white outline-none focus:border-[#6370f8]"
                    />
                    {needsLyrics && (
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#8b94ab]">
                        <span>限定改词区间（可选，区间外 PCM 逐采样一致）：</span>
                        <input
                          type="number"
                          step="any"
                          min={selectedPhrase.start}
                          max={selectedPhrase.end}
                          value={boundedStart}
                          onChange={(e) => setBoundedStart(e.target.value)}
                          placeholder={`起点 ${selectedPhrase.start.toFixed(2)}s`}
                          className="w-24 rounded-md border border-[#252c3f] bg-[#161a24] px-2 py-1 text-xs text-white outline-none focus:border-[#6370f8]"
                        />
                        <span>–</span>
                        <input
                          type="number"
                          step="any"
                          min={selectedPhrase.start}
                          max={selectedPhrase.end}
                          value={boundedEnd}
                          onChange={(e) => setBoundedEnd(e.target.value)}
                          placeholder={`终点 ${selectedPhrase.end.toFixed(2)}s`}
                          className="w-24 rounded-md border border-[#252c3f] bg-[#161a24] px-2 py-1 text-xs text-white outline-none focus:border-[#6370f8]"
                        />
                        {(boundedStart || boundedEnd) && (
                          <button
                            type="button"
                            onClick={() => {
                              setBoundedStart('')
                              setBoundedEnd('')
                              setManualLyrics(cover ? committedLyrics(cover, selectedPhrase.phrase_id) : '')
                            }}
                            className="cursor-pointer text-[#9aa4bd] hover:text-white"
                          >
                            清除区间
                          </button>
                        )}
                      </div>
                    )}
                    {preflightWarning && (
                      <div className="break-words rounded-lg border border-[#fbbf24]/30 bg-[#fbbf24]/10 px-3 py-2 text-xs text-[#fbbf24]">
                        {preflightWarning}
                      </div>
                    )}
                    <div className="flex justify-end gap-2">
                      <V3GhostButton onClick={() => setManualOpen(false)}>收起</V3GhostButton>
                      <V3PrimaryButton disabled={resinging || (needsLyrics && !manualLyrics.trim())} onClick={handleForceResing}>
                        <RefreshCw className={cn('h-3.5 w-3.5', resinging && 'animate-spin')} />
                        <span>{resinging ? '正在生成候选 B...' : '生成候选 B'}</span>
                      </V3PrimaryButton>
                    </div>
                  </div>
                )}
              </div>

              {/* Footer Action Bar */}
              <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[#1e2331] pt-4">
                <div className="flex items-center gap-2">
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

                <div className="flex flex-wrap items-center gap-2.5">
                  <V3GhostButton
                    disabled={savingDecision}
                    onClick={() => void handleAdopt('A', true)}
                    className="px-4 py-2 text-xs"
                  >
                    保留 A
                  </V3GhostButton>
                  <V3PrimaryButton
                    disabled={!canAdoptB || savingDecision}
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
