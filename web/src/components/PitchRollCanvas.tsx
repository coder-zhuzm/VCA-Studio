import { useEffect, useRef, useState } from 'react'
import type { ScoreNote, ScorePhrase, VocalScore } from '../api/v2'

interface PitchRollCanvasProps {
  score: VocalScore
  selectedPhraseId: string | null
  scaleLock: boolean
  onNotePitchChange: (phraseId: string, noteId: string, newMidi: number) => void
}

const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
const ROW_H = 18
const PX_PER_SEC = 140
const LEFT_PAD = 48

function midiToLabel(midi: number): string {
  const octave = Math.floor(midi / 12) - 1
  return `${NOTE_NAMES[((midi % 12) + 12) % 12]}${octave}`
}

function snapToScale(midi: number, scalePcs: number[]): number {
  if (!scalePcs.length) return midi
  const allowed = new Set(scalePcs.map((p) => ((p % 12) + 12) % 12))
  if (allowed.has(((midi % 12) + 12) % 12)) return midi
  for (let d = 1; d <= 6; d += 1) {
    if (allowed.has((((midi + d) % 12) + 12) % 12)) return midi + d
    if (allowed.has((((midi - d) % 12) + 12) % 12)) return midi - d
  }
  return midi
}

export function PitchRollCanvas({
  score,
  selectedPhraseId,
  scaleLock,
  onNotePitchChange,
}: PitchRollCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [dragging, setDragging] = useState<{ phraseId: string; noteId: string } | null>(null)

  const phrases: ScorePhrase[] = score.phrases ?? []
  const activePhrase =
    phrases.find((p) => p.id === selectedPhraseId) ?? (phrases.length > 0 ? phrases[0] : null)
  const notes: ScoreNote[] = activePhrase?.notes ?? []
  const scalePcs = score.detected_key?.scale_pitch_classes ?? [0, 2, 4, 5, 7, 9, 11]

  const minStart = activePhrase ? Math.max(0, activePhrase.start - 0.3) : 0
  const maxEnd = activePhrase ? Math.max(activePhrase.end + 0.5, minStart + 3.0) : 4.0
  const allMidis = notes.filter((n) => n.type !== 'rest').map((n) => n.midi)
  const minMidi = allMidis.length ? Math.min(...allMidis) - 5 : 54
  const maxMidi = allMidis.length ? Math.max(...allMidis) + 5 : 74
  const numRows = Math.max(12, maxMidi - minMidi + 1)

  const width = Math.max(680, Math.ceil(LEFT_PAD + (maxEnd - minStart) * PX_PER_SEC + 40))
  const height = numRows * ROW_H + 24

  const midiToY = (m: number) => (maxMidi - m) * ROW_H + 10
  const yToMidi = (y: number) => Math.round(maxMidi - (y - 10) / ROW_H)
  const secToX = (sec: number) => LEFT_PAD + (sec - minStart) * PX_PER_SEC

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.clearRect(0, 0, width, height)
    const allowedSet = new Set(scalePcs.map((p) => ((p % 12) + 12) % 12))

    // Draw pitch grid with subtle highlight for in-scale rows
    for (let m = minMidi; m <= maxMidi; m += 1) {
      const y = midiToY(m)
      const inScale = allowedSet.has(((m % 12) + 12) % 12)
      ctx.fillStyle = inScale ? '#1a2234' : '#111622'
      ctx.fillRect(LEFT_PAD, y, width - LEFT_PAD, ROW_H)

      ctx.strokeStyle = '#252f45'
      ctx.beginPath()
      ctx.moveTo(LEFT_PAD, y + ROW_H)
      ctx.lineTo(width, y + ROW_H)
      ctx.stroke()

      // Left pitch labels
      ctx.fillStyle = inScale ? '#93c5fd' : '#64748b'
      ctx.font = '11px monospace'
      ctx.fillText(midiToLabel(m), 6, y + ROW_H - 5)
    }

    // Draw original RMVPE continuous F0 curve overlay
    const f0 = score.f0_reference
    if (f0 && f0.hz.length > 0 && f0.hop_sec > 0) {
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.55)'
      ctx.lineWidth = 1.6
      ctx.beginPath()
      let started = false
      const i0 = Math.max(0, Math.floor(minStart / f0.hop_sec))
      const i1 = Math.min(f0.hz.length - 1, Math.ceil(maxEnd / f0.hop_sec))
      for (let i = i0; i <= i1; i += 1) {
        const hz = f0.hz[i]
        if (hz <= 45) {
          started = false
          continue
        }
        const mFloat = 69 + 12 * Math.log2(hz / 440)
        const x = secToX(i * f0.hop_sec)
        const y = midiToY(mFloat) + ROW_H / 2
        if (!started) {
          ctx.moveTo(x, y)
          started = true
        } else {
          ctx.lineTo(x, y)
        }
      }
      ctx.stroke()
    }

    // Draw Hanzi note blocks
    for (const note of notes) {
      if (note.type === 'rest') continue
      const x = secToX(note.start)
      const w = Math.max(20, (note.end - note.start) * PX_PER_SEC - 2)
      const y = midiToY(note.midi) + 1
      const h = ROW_H - 2

      const isActive = dragging?.noteId === note.id
      ctx.fillStyle =
        note.type === 'slur'
          ? isActive
            ? '#38bdf8'
            : '#0284c7'
          : isActive
            ? '#34d399'
            : '#10b981'
      ctx.beginPath()
      ctx.roundRect(x, y, w, h, 4)
      ctx.fill()

      ctx.fillStyle = '#0b1120'
      ctx.font = 'bold 12px sans-serif'
      const label = note.type === 'slur' ? '—' : `${note.char}${note.pinyin ? `(${note.pinyin})` : ''}`
      ctx.fillText(label, x + 5, y + h - 4, w - 8)
    }
  }, [score, activePhrase, notes, scalePcs, dragging, width, height, minMidi, maxMidi, minStart, maxEnd])

  const handlePointerDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!activePhrase || !canvasRef.current) return
    const rect = canvasRef.current.getBoundingClientRect()
    const x = e.clientX - rect.left
    const y = e.clientY - rect.top
    for (const note of notes) {
      if (note.type === 'rest') continue
      const nx = secToX(note.start)
      const nw = Math.max(20, (note.end - note.start) * PX_PER_SEC - 2)
      const ny = midiToY(note.midi)
      if (x >= nx && x <= nx + nw && y >= ny && y <= ny + ROW_H) {
        setDragging({ phraseId: activePhrase.id, noteId: note.id })
        return
      }
    }
  }

  const handlePointerMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragging || !canvasRef.current) return
    const rect = canvasRef.current.getBoundingClientRect()
    const rawMidi = Math.max(36, Math.min(96, yToMidi(e.clientY - rect.top)))
    // Red Line #8: Scale Lock ON by default; hold Alt to temporarily allow out-of-scale semitones
    const effectiveLock = scaleLock && !e.altKey
    const targetMidi = effectiveLock ? snapToScale(rawMidi, scalePcs) : rawMidi
    onNotePitchChange(dragging.phraseId, dragging.noteId, targetMidi)
  }

  const handlePointerUp = () => {
    if (dragging) setDragging(null)
  }

  return (
    <div style={{ overflowX: 'auto', border: '1px solid #252f45', borderRadius: 8, background: '#0f172a' }}>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{ display: 'block', cursor: dragging ? 'ns-resize' : 'pointer' }}
        onMouseDown={handlePointerDown}
        onMouseMove={handlePointerMove}
        onMouseUp={handlePointerUp}
        onMouseLeave={handlePointerUp}
      />
    </div>
  )
}
