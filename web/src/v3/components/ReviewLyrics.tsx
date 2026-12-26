import { memo, useEffect, useRef, useState } from 'react'
import { type V3CoverRecord, v3Api } from '../../api/v3'
import { LyricsLookup } from '../../components/LyricsLookup'
import { activeLineAt, type LyricLine, type WordCue } from '../lib/reviewLyrics'

const chip =
  'rounded-lg border border-[#354058] px-2.5 py-1.5 text-xs text-[#c8cde0] hover:border-[#7e8aff] disabled:opacity-40'
const stamp = (v: number) => `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, '0')}`
const scrolling = (container: HTMLElement, target: HTMLElement) => {
  const dy = target.getBoundingClientRect().top - container.getBoundingClientRect().top
  container.scrollTop += dy - (container.clientHeight - target.offsetHeight) / 2
}
const CueRows = memo(function CueRows({
  lines,
  index,
  override,
  follow,
  onSeek,
}: {
  lines: LyricLine[]
  index: number
  override: LyricLine | null
  follow: boolean
  onSeek: (sec: number) => void
}) {
  const list = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const active = list.current?.querySelector<HTMLElement>('[aria-current="true"]')
    if (follow && list.current && active) scrolling(list.current, active)
  }, [index, follow])
  return (
    <div
      role="listbox"
      aria-label="整首歌词"
      className="max-h-40 overflow-y-auto rounded-lg bg-[#10131b] p-1"
      ref={list}
    >
      {lines.map((base, i) => {
        const row = i === index && override ? override : base
        return (
          <button
            key={base.id}
            type="button"
            role="option"
            aria-selected={index === i}
            aria-current={index === i}
            onKeyDown={(e) => {
              const step = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0
              if (step) {
                e.preventDefault()
                list.current
                  ?.querySelectorAll<HTMLButtonElement>('[role="option"]')
                  [Math.max(0, Math.min(lines.length - 1, i + step))]?.focus()
              }
            }}
            onClick={() => onSeek(base.start)}
            className={
              'flex w-full items-center gap-3 rounded-md px-2 py-1.5 text-left text-sm ' +
              (index === i ? 'bg-[#252940] text-white' : 'text-[#a1aac2] hover:bg-[#1a1f2f]')
            }
          >
            <span className="font-mono text-[11px] text-[#939eb7]">{stamp(base.start)}</span>
            <span>{row.text || '未确认原词'}</span>
            {row.text && row.confidence === 'uncertain' && (
              <small className="ml-auto whitespace-nowrap text-[#d1b878]">待校准</small>
            )}
          </button>
        )
      })}
    </div>
  )
})

export function ReviewLyrics({
  lines,
  duration,
  time,
  overlay,
  side,
  playing,
  onSeek,
  playable,
  loop,
  onWholeSong,
  cover,
  offline,
  onUpdated,
  onError,
}: {
  lines: LyricLine[]
  duration: number
  time: number
  overlay: LyricLine | null
  side: 'A' | 'B'
  playing: boolean
  onSeek: (sec: number) => void
  playable: boolean
  loop: boolean
  onWholeSong: () => void
  cover: V3CoverRecord
  offline: boolean
  onUpdated: (value: V3CoverRecord) => void
  onError: (e: unknown) => void
}) {
  const [follow, setFollow] = useState(true),
    [open, setOpen] = useState(false)
  const [draft, setDraft] = useState(cover.lyrics_text || ''),
    [busy, setBusy] = useState(false)
  const [completeRecording, setCompleteRecording] = useState(false)
  const alive = useRef(false),
    pending = useRef(false)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])
  const idx = activeLineAt(lines, time)
  const cue = idx < 0 ? null : overlay?.id === lines[idx].id ? overlay : lines[idx]
  const token = cue?.words.findIndex((w) => time >= w.start && time < w.end) ?? -1
  const direct = !overlay || !cue || overlay.id !== cue.id || side !== 'B'
  const submit = async (text: string) => {
    if (pending.current) return
    pending.current = true
    setBusy(true)
    try {
      const res = await v3Api.alignLyrics(cover.id, {
        lyrics_text: text.trim(),
        expected_version: cover.version,
      })
      if (!alive.current) return
      onUpdated(res.cover)
      setOpen(false)
    } catch (e) {
      if (alive.current) onError(e)
    } finally {
      pending.current = false
      if (alive.current) setBusy(false)
    }
  }
  return (
    <section aria-label="同步歌词" className="mt-4 space-y-3 border-t border-[#252c3c] pt-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="m-0 mr-auto text-sm font-semibold text-white">同步歌词</h2>
        {playable && (
          <button type="button" aria-pressed={!loop} className={chip} onClick={onWholeSong}>
            {loop ? '整曲试听' : '整曲模式'}
          </button>
        )}
        {lines.length > 0 && (
          <button type="button" aria-pressed={follow} className={chip} onClick={() => setFollow(!follow)}>
            {follow ? '歌词跟随中' : '恢复跟随'}
          </button>
        )}
        {lines.length > 0 && (
          <a
            className={chip}
            href={v3Api.lyricsLrcUrl(cover.id)}
            download
            title="使用当前采用版本及可用的时间轴"
          >
            导出采用版 LRC
          </a>
        )}
        <button type="button" className={chip} aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? '收起匹配' : '匹配或导入歌词'}
        </button>
      </div>
      <div className="flex flex-wrap items-baseline gap-2" data-testid="live-audition-lyrics">
        <small className="rounded bg-[#222a40] px-2 py-1 text-[#acb9f7]">
          {playing ? '正在听' : '播放位置'} · {direct ? 'A 直出' : 'B 候选'}
        </small>
        <span className="text-base text-[#dce0ee]">
          {cue
            ? cue.words.length
              ? cue.words.map((w, i) => (
                  <button
                    key={i}
                    type="button"
                    aria-label={`跳到本句第${i+1}字：${w.text}`}
                    title={`${w.start.toFixed(3)} 秒`}
                    onClick={()=>onSeek(w.start)}
                    data-active={i === token}
                    className={`cursor-pointer rounded px-0.5 hover:bg-[#303a62] ${i === token ? 'bg-[#5661ba] font-semibold text-white' : ''}`}
                  >
                    {w.text}
                  </button>
                ))
              : cue.text || '本句歌词未确认'
            : lines.length
              ? '间奏 / 无匹配乐句'
              : '尚无歌词时间轴'}
        </span>
        {cue && !cue.words.length && (
          <small className="text-[#d1b878]">{cue.confidence === 'uncertain' ? '时间待校准' : '仅逐句'}</small>
        )}
      </div>
      {lines.length > 0 && (
        <CueRows lines={lines} index={idx} override={overlay} follow={follow} onSeek={onSeek} />
      )}
      {open && (
        <div className="space-y-2 rounded-xl bg-[#101520] p-3" data-lyrics-controls>
          {duration > 0 && (
            <label className="flex items-center gap-2 text-xs text-[#adb6ca]">
              <input
                type="checkbox"
                checked={completeRecording}
                onChange={(e) => setCompleteRecording(e.target.checked)}
              />
              这是未剪辑的整曲；匹配时使用时长 {stamp(duration)}
            </label>
          )}
          <LyricsLookup
            enableAutoMatch
            duration={completeRecording ? duration : undefined}
            currentText={draft}
            onApply={setDraft}
            seed={cover.title}
            offline={offline}
          />
          <textarea
            rows={3}
            maxLength={1048576}
            aria-label="整曲歌词草稿"
            placeholder="粘贴歌词或带时间戳的 LRC"
            disabled={busy}
            className="w-full rounded-lg border border-[#2c344b] bg-[#141923] p-2 text-sm text-white"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
          />
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              className={chip}
              disabled={busy || !draft.trim()}
              onClick={() => void submit(draft)}
            >
              {busy ? '本地对齐中…' : '确认补齐缺词并对齐'}
            </button>
            {!draft.trim() && (
              <button type="button" className={chip} disabled={busy} onClick={() => void submit('')}>
                本地识词并对齐
              </button>
            )}
            <small className="text-[#9ba5be]">保留已校对歌词和采用的改词，不重跑换声。</small>
          </div>
        </div>
      )}
    </section>
  )
}

// Bounded edits target the accepted score, not a speculative B preview. Intervals include melisma tails.
export function LyricRangePicker({
  words,
  onPick,
  start,
  end,
}: {
  words: WordCue[]
  onPick: (value: { start: number; end: number; text: string }) => void
  start: string
  end: string
}) {
  const [anchor, setAnchor] = useState<number | null>(null)
  if (!words.length)
    return <p className="text-xs text-[#c3ac71]">本句没有可靠的逐字时间，仍可手动调整区间。</p>
  return (
    <div aria-label="采用版选词" className="space-y-1">
      <small className="text-[#a3acc0]">
        {anchor === null
          ? '点选一个字；再点另一个字可扩展选区。'
          : '再点一个字确定范围，或直接修改下方文字。'}
      </small>
      <div className="flex flex-wrap gap-1">
        {words.map((w, i) => (
          <button
            key={i}
            type="button"
            aria-label={`选择第${i + 1}字：${w.text}`}
            aria-pressed={start !== '' && end !== '' && w.start >= Number(start) && w.end <= Number(end)}
            className="rounded border border-[#313b53] px-2 py-1 text-xs text-[#c3cbe0] aria-pressed:bg-[#404b91] aria-pressed:text-white"
            onClick={() => {
              const from = Math.min(anchor ?? i, i),
                to = Math.max(anchor ?? i, i)
              onPick({
                start: words[from].start,
                end: words[to].end,
                text: words
                  .slice(from, to + 1)
                  .map((t) => t.text)
                  .join(''),
              })
              setAnchor(anchor === null ? i : null)
            }}
          >
            {w.text}
          </button>
        ))}
      </div>
    </div>
  )
}
