// All times in the lyric workspace are absolute song seconds, including take snapshots.
// Text adoption and media selection are deliberately separate: original A is immutable.
import type { V3CoverRecord, V3ScorePhrase } from '../../api/v3'

type LyricPhrase = V3ScorePhrase
export interface TakeText {
  take_id?: string
  score_snapshot?: LyricPhrase
  lyrics_snapshot?: { orig_lyrics?: string; new_lyrics?: string }
}
export interface WordCue {
  text: string
  start: number
  end: number
}
export interface LyricLine {
  id: string
  start: number
  end: number
  text: string
  words: WordCue[]
  editableWords: WordCue[]
  phrase?: LyricPhrase
  confidence: 'word' | 'line' | 'uncertain'
  reason: string
}
const normalized = (s: string) => s.replace(/[\s\p{P}\p{Z}]/gu, '')
export const phraseText = (p?: LyricPhrase) => (p?.new_lyrics || p?.orig_lyrics || '').trim()
const finiteSpan = (s: number, e: number) => Number.isFinite(s) && Number.isFinite(e) && s >= 0 && e > s

function noteWordRanges(p: LyricPhrase | undefined): WordCue[] {
  if (!p) return []
  const arr: WordCue[] = []
  let end = -1
  for (const n of p.notes || []) {
    if (
      !finiteSpan(n.start, n.end) ||
      n.start < p.start - 0.001 ||
      n.end > p.end + 0.001 ||
      n.start + 0.001 < end
    )
      return []
    end = n.end
    if (n.type === 'rest') continue
    if (n.type === 'slur' || n.char === '-') {
      if (!arr.length) return []
      arr[arr.length - 1].end = n.end
    } else if (n.char?.trim()) arr.push({ text: n.char, start: n.start, end: n.end })
    else return []
  }
  return arr
}

export function wordCues(p: LyricPhrase | undefined): WordCue[] {
  const a = p?.lyric_alignment
  if (!p || a?.status !== 'aligned' || a.level !== 'word' || a.confidence !== 'high') return []
  // Reflow may copy the original alignment metadata into a newly rendered score. Its timings
  // are a synthesis plan, not fresh acoustic evidence of where the edited syllables landed.
  if (
    p.lyric_modified ||
    (p.lyrics_revision || 0) > 0 ||
    (p.orig_lyrics && p.new_lyrics && p.orig_lyrics !== p.new_lyrics)
  )
    return []
  const words = a.words
  if (
    !Array.isArray(words) ||
    !words.length ||
    !words.every(
      (w, i) =>
        typeof w?.text === 'string' &&
        w.text.trim() &&
        finiteSpan(w.start, w.end) &&
        w.start >= p.start - 0.001 &&
        w.end <= p.end + 0.001 &&
        (!i || w.start >= words[i - 1].end),
    )
  )
    return []
  return normalized(words.map((w) => w.text).join('')) === normalized(phraseText(p)) ? words : []
}
function line(id: string, start: number, end: number, p?: LyricPhrase, fallback = ''): LyricLine {
  const words = wordCues(p),
    a = p?.lyric_alignment
  const text = p?.lyrics_source === 'missing' ? '' : phraseText(p) || fallback
  const slots = words.length ? noteWordRanges(p) : []
  const editableWords =
    slots.length === words.length &&
    slots.every(
      (n, i) =>
        n.text === words[i].text &&
        Math.abs(n.start - words[i].start) < 0.001 &&
        Math.abs(n.end - words[i].end) < 0.001,
    )
      ? slots
      : []
  return {
    id,
    start,
    end,
    text,
    phrase: p,
    words,
    editableWords,
    confidence: words.length
      ? 'word'
      : a?.status === 'aligned' && a.confidence === 'high'
        ? 'line'
        : 'uncertain',
    reason: a?.reason || '',
  }
}
export function directLines(c: V3CoverRecord) {
  const recorded = c.direct_score?.phrases
  const current = (c.score?.phrases || []) as LyricPhrase[]
  const saved = (c.artifacts?.direct_phrase_scores || {}) as Record<string, LyricPhrase>
  const originals = new Map((recorded || []).map((p) => [p.id, p]))
  const rows = current.length ? current : recorded || []
  return rows
    .filter((p) => finiteSpan(p.start, p.end))
    .map((p) => {
      const possiblyChanged =
        p.lyric_modified ||
        (p.lyrics_revision || 0) > 0 ||
        (p.orig_lyrics && p.new_lyrics && p.orig_lyrics !== p.new_lyrics) ||
        !!c.artifacts?.preview_takes?.[p.id] ||
        !!c.artifacts?.candidate_takes?.[p.id] ||
        c.decisions?.phrases?.[p.id]?.choice === 'B'
      const raw = originals.get(p.id) || saved[p.id] || (!possiblyChanged ? p : undefined)
      return line(p.id, raw?.start ?? p.start, raw?.end ?? p.end, raw)
    })
    .sort((a, b) => a.start - b.start)
}
export function acceptedLine(c: V3CoverRecord, id: string, direct?: LyricLine) {
  const decision = c.decisions?.phrases?.[id]
  if (decision?.choice !== 'B') return direct
  const p = c.score?.phrases?.find((p) => p.id === id)
  if (!p) return undefined
  const take = decision.take_id
    ? (c.artifacts?.candidate_takes?.[id]?.[decision.take_id] as TakeText | undefined)
    : undefined
  const original = take?.score_snapshot
  // Bounded legacy snapshots can describe the clip bounds while their notes span the phrase.
  const snap = original ? { ...original, start: p.start, end: p.end } : undefined
  const hint = take?.lyrics_snapshot?.new_lyrics || take?.lyrics_snapshot?.orig_lyrics || ''
  return line(id, p.start, p.end, snap, hint)
}
export function candidateLine(base: LyricLine, take?: TakeText) {
  if (!take) return line(base.id, base.start, base.end)
  const words = take.lyrics_snapshot?.new_lyrics || take.lyrics_snapshot?.orig_lyrics || ''
  const snap = take.score_snapshot ? { ...take.score_snapshot, start: base.start, end: base.end } : undefined
  return line(base.id, base.start, base.end, snap, words)
}
export function activeLineAt(lines: LyricLine[], time: number): number {
  let lo = 0,
    hi = lines.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (lines[mid].start <= time) lo = mid + 1
    else hi = mid
  }
  const idx = lo - 1
  return idx >= 0 && time < lines[idx].end ? idx : -1
}
