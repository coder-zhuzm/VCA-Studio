import { useEffect, useRef } from 'react'

interface PhraseNote {
  id?: string
  start: number
  end: number
  midi: number
  char: string
  type?: string
}

export function F0PhraseCanvas({
  startSec,
  endSec,
  currentTimeSec,
  f0Hz,
  f0HopSec,
  f0OffsetSec = 0,
  notes,
  activeSide,
  onSeek,
}: {
  startSec: number
  endSec: number
  currentTimeSec: number
  f0Hz: number[]
  f0HopSec: number
  f0OffsetSec?: number
  notes: PhraseNote[]
  activeSide: 'A' | 'B'
  onSeek?: (sec: number) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const dur = Math.max(0.2, endSec - startSec)
  const lyricNotes = notes.filter((n) => n.type !== 'rest')

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const dpr = window.devicePixelRatio || 1
    const rect = canvas.getBoundingClientRect()
    const w = Math.max(300, Math.round(rect.width))
    const h = Math.max(150, Math.round(rect.height))
    canvas.width = w * dpr
    canvas.height = h * dpr

    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.scale(dpr, dpr)
    ctx.clearRect(0, 0, w, h)

    const chartH = h - 42

    // Background grid
    ctx.strokeStyle = 'rgba(255,255,255,0.05)'
    ctx.lineWidth = 1
    for (let r = 1; r <= 4; r++) {
      const y = (chartH / 5) * r
      ctx.beginPath()
      ctx.moveTo(0, y)
      ctx.lineTo(w, y)
      ctx.stroke()
    }

    // Extract F0 slice inside [startSec, endSec]
    const ptsOrig: Array<{ x: number; midi: number }> = []
    if (f0Hz.length > 0 && f0HopSec > 0) {
      const i0 = Math.max(0, Math.floor((startSec - f0OffsetSec) / f0HopSec))
      const i1 = Math.min(f0Hz.length, Math.ceil((endSec - f0OffsetSec) / f0HopSec))
      for (let i = i0; i < i1; i++) {
        const hz = f0Hz[i]
        if (hz > 40 && Number.isFinite(hz)) {
          const t = f0OffsetSec + i * f0HopSec
          const x = ((t - startSec) / dur) * w
          const midi = 69 + 12 * Math.log2(hz / 440)
          ptsOrig.push({ x, midi })
        }
      }
    }

    // Compute pitch display range (MIDI)
    const allMidis = [
      ...ptsOrig.map((p) => p.midi),
      ...lyricNotes.map((n) => Number(n.midi || 60)).filter((m) => m > 20),
    ]
    const minMidi = allMidis.length ? Math.min(...allMidis) - 3 : 52
    const maxMidi = allMidis.length ? Math.max(...allMidis) + 3 : 74
    const span = Math.max(8, maxMidi - minMidi)
    const midiToY = (m: number) => chartH - ((m - minMidi) / span) * (chartH - 22) - 10

    // Highlight active character column
    const relTime = currentTimeSec - startSec
    const activeNote = lyricNotes.find((n) => currentTimeSec >= n.start && currentTimeSec <= n.end)
    if (activeNote) {
      const x0 = Math.max(0, ((activeNote.start - startSec) / dur) * w)
      const x1 = Math.min(w, ((activeNote.end - startSec) / dur) * w)
      ctx.fillStyle = 'rgba(99, 112, 248, 0.14)'
      ctx.fillRect(x0, 0, Math.max(12, x1 - x0), h)
    }

    // Vertical syllable grid lines + bottom character labels
    ctx.strokeStyle = 'rgba(255,255,255,0.045)'
    ctx.fillStyle = '#9aa4bd'
    ctx.font = '13px "PingFang SC", "Microsoft YaHei", Inter, sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'

    lyricNotes.forEach((n) => {
      const x0 = Math.max(0, ((n.start - startSec) / dur) * w)
      const x1 = Math.min(w, ((n.end - startSec) / dur) * w)
      ctx.beginPath()
      ctx.setLineDash([3, 3])
      ctx.moveTo(x0, 0)
      ctx.lineTo(x0, h)
      ctx.stroke()
      ctx.setLineDash([])

      const isAct = activeNote === n
      ctx.fillStyle = isAct ? '#ffffff' : '#8b94ab'
      ctx.fillText(n.char || '·', (x0 + x1) / 2, chartH + 22)
    })

    // Separator above lyric strip
    ctx.strokeStyle = 'rgba(255,255,255,0.07)'
    ctx.beginPath()
    ctx.moveTo(0, chartH)
    ctx.lineTo(w, chartH)
    ctx.stroke()

    // Draw original F0 contour (dashed muted line)
    if (ptsOrig.length > 1) {
      ctx.beginPath()
      ctx.setLineDash([4, 4])
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)'
      ctx.lineWidth = 1.6
      let penDown = false
      for (let i = 0; i < ptsOrig.length; i++) {
        const p = ptsOrig[i]
        const prev = i > 0 ? ptsOrig[i - 1] : null
        const gap = prev ? p.x - prev.x : 0
        if (!penDown || gap > (w / dur) * 0.08) {
          ctx.moveTo(p.x, midiToY(p.midi))
          penDown = true
        } else {
          ctx.lineTo(p.x, midiToY(p.midi))
        }
      }
      ctx.stroke()
      ctx.setLineDash([])
    }

    // Draw refined / target F0 contour (smooth solid indigo line)
    const drawTargetCurve = () => {
      const curvePts =
        ptsOrig.length > 2
          ? ptsOrig.map((p, i) => {
              // Subtle smoothing visualization for refined contour
              const prev = ptsOrig[Math.max(0, i - 1)].midi
              const next = ptsOrig[Math.min(ptsOrig.length - 1, i + 1)].midi
              const smooth = 0.25 * prev + 0.5 * p.midi + 0.25 * next
              return { x: p.x, y: midiToY(smooth) }
            })
          : lyricNotes.flatMap((n) => [
              { x: ((n.start - startSec) / dur) * w, y: midiToY(Number(n.midi || 60)) },
              { x: ((n.end - startSec) / dur) * w, y: midiToY(Number(n.midi || 60)) },
            ])

      if (curvePts.length < 2) return
      ctx.beginPath()
      ctx.strokeStyle = activeSide === 'B' ? '#8691ff' : '#94a3b8'
      ctx.lineWidth = activeSide === 'B' ? 2.6 : 2.0
      ctx.lineJoin = 'round'
      ctx.lineCap = 'round'
      let started = false
      for (let i = 0; i < curvePts.length; i++) {
        const p = curvePts[i]
        const prev = i > 0 ? curvePts[i - 1] : null
        if (!started || (prev && p.x - prev.x > (w / dur) * 0.09)) {
          ctx.moveTo(p.x, p.y)
          started = true
        } else {
          ctx.lineTo(p.x, p.y)
        }
      }
      ctx.stroke()

      // Playhead dot on curve when within phrase
      if (relTime >= 0 && relTime <= dur) {
        const px = (relTime / dur) * w
        let nearest = curvePts[0]
        let bestDist = Infinity
        for (const pt of curvePts) {
          const d = Math.abs(pt.x - px)
          if (d < bestDist) {
            bestDist = d
            nearest = pt
          }
        }
        ctx.beginPath()
        ctx.arc(px, nearest.y, 4.5, 0, Math.PI * 2)
        ctx.fillStyle = '#ffffff'
        ctx.fill()
        ctx.lineWidth = 2.5
        ctx.strokeStyle = '#6370f8'
        ctx.stroke()
      }
    }

    drawTargetCurve()
  }, [startSec, endSec, currentTimeSec, f0Hz, f0HopSec, f0OffsetSec, notes, activeSide, dur, lyricNotes])

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSeek || !canvasRef.current) return
    const rect = canvasRef.current.getBoundingClientRect()
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    onSeek(startSec + frac * dur)
  }

  return (
    <div className="overflow-hidden rounded-xl border border-[#222738] bg-[#10131a]">
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        className="block h-[196px] w-full cursor-pointer"
      />
    </div>
  )
}
