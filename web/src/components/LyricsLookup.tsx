import { useEffect, useId, useRef, useState } from 'react'
import { ApiRequestError, v2Api, type AppSettingsInfo, type LyricSongCandidate, type LyricSource, type LyricFetchSource } from '../api/v2'
import './lyricsLookup.css'

const sourceNames: Record<LyricSource, string> = { qq: 'QQ音乐', wy: '网易云音乐', kw: '酷我音乐' }
const directNames = { kg: '酷狗音乐', mg: '咪咕音乐' }
const allNames = { ...sourceNames, ...directNames }
const keyChanged = 'vca:lyrics-key-changed'

export function lyricTitleSeed(filename?: string) {
  return (filename ?? '').split(/[\\/]/).pop()?.replace(/\.(?:wav|mp3|flac|m4a|aac|ogg)$/i, '').trim() ?? ''
}

function useSettings(refreshWhen?: boolean) {
  const [settings, setSettings] = useState<AppSettingsInfo | null>(null)
  const [failed, setFailed] = useState(false)
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const changed = () => setRevision(v => v + 1)
    window.addEventListener(keyChanged, changed)
    return () => window.removeEventListener(keyChanged, changed)
  }, [])
  useEffect(() => {
    let live = true
    setFailed(false)
    setSettings(null)
    // This is local server state. Opening the panel never calls the provider.
    v2Api.getSettings().then(({ settings: next }) => {
      if (live) setSettings(next)
    }).catch(() => { if (live) setFailed(true) })
    return () => { live = false }
  }, [refreshWhen, revision])
  return { settings, failed, retry: () => setRevision(v => v + 1) }
}

function KeyEditor({ configured }: { configured: boolean }) {
  const [value, setValue] = useState('')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  return <details className="lyrics-key" onToggle={e => { if (!e.currentTarget.open) setValue('') }}>
    <summary>妖狐 API 密钥 · {configured ? '已配置' : '未配置'}</summary>
    <div className="lyrics-fields">
      <input aria-label="妖狐 API 密钥" autoComplete="off" type="password" value={value} maxLength={512}
        placeholder={configured ? '输入新的密钥以替换' : '输入会员密钥'} onChange={e => { setValue(e.target.value); setMessage('') }} />
      <button type="button" disabled={busy || !value.trim()} onClick={async () => {
        if (busy || !value.trim()) return
        setBusy(true)
        try {
          await v2Api.updateSettings({ yaohud_api_key: value.trim() })
          setValue('')
          setMessage('已保存到本机，V2 和 V3 共用。')
          window.dispatchEvent(new Event(keyChanged))
        } catch { setMessage('未能保存。请检查本机服务后重试。') }
        finally { setBusy(false) }
      }}>保存密钥</button>
    </div>
    {message && <small role="status">{message}</small>}
  </details>
}

export function LyricsKeySettings() {
  const { settings, failed, retry } = useSettings()
  return <section className="lyrics-lookup">
    {settings ? <KeyEditor configured={settings.has_yaohud_key} /> : (failed
      ? <button type="button" onClick={retry}>重试读取搜词设置</button>
      : <small>正在读取本机搜词设置…</small>)}
  </section>
}

function durationLabel(value?: number | null) {
  if (!value || !Number.isFinite(value) || value <= 0) return ''
  const s = Math.round(value)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

type Preview = { label: string; text: string; local?: boolean; evidence?: string; suggested?: boolean }
interface LookupProps {
  currentText: string
  onApply: (text: string) => void
  seed?: string
  duration?: number
  initialArtist?: string
  onQueryChange?: (title: string, artist: string) => void
  enableAutoMatch?: boolean
  offline?: boolean
}
export function LyricsLookup({ currentText, onApply, seed = '', duration, initialArtist = '', onQueryChange, enableAutoMatch = false, offline }: LookupProps) {
  const { settings, failed, retry } = useSettings(offline)
  const online = !!settings?.has_yaohud_key && settings.offline_mode === false && !offline
  const isOffline = !!offline || !!settings?.offline_mode
  const [q, setQ] = useState(seed)
  const [artist, setArtist] = useState(initialArtist)
  const [source, setSource] = useState<LyricSource | 'auto'>('auto')
  const [directSource, setDirectSource] = useState<'kg' | 'mg'>('kg')
  const [trackId, setTrackId] = useState('')
  const [songs, setSongs] = useState<LyricSongCandidate[]>([])
  const [searchOpen, setSearchOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [info, setInfo] = useState('')
  const [preview, setPreview] = useState<Preview | null>(null)
  const pending = useRef<AbortController | null>(null)
  const generation = useRef(0)
  const fileInput = useRef<HTMLInputElement>(null)
  const panelId = useId()

  const invalidate = () => {
    generation.current++
    pending.current?.abort()
    pending.current = null
  }
  const resetLookup = () => {
    invalidate()
    setPreview(null)
    setSongs([])
    setInfo('')
    setBusy(false)
  }
  useEffect(() => {
    if (!online) {
      invalidate()
      setSongs([])
      setBusy(false)
      setPreview(p => p?.local ? p : null)
      setInfo('')
    }
    return invalidate
  }, [online])
  const safeFailure: Record<number, string> = {
    400: '请检查本机密钥与查询条件，再试一次。',
    401: '密钥未获认可，请在本机重新配置。',
    403: '该密钥没有此平台的接口权限，可换平台或导入本地歌词。',
    409: '候选已过期或曲目版本已变化，请重新搜索并核对版本。',
    422: '缺少可核验的曲目标识或时间轴歌词，请换一个版本或导入本地歌词。',
    429: '查询过于频繁，请稍后再试。',
    503: '在线搜词不可用，请检查本机离线设置，或导入本地歌词。',
    504: '歌词服务超时，请稍后重试或换平台。',
  }
  const run = async (task: (signal: AbortSignal) => Promise<void>) => {
    if (!online) return
    invalidate()
    const id = generation.current
    const controller = new AbortController()
    pending.current = controller
    setBusy(true); setInfo(''); setPreview(null)
    try { await task(controller.signal) }
    catch (error) {
      // Never echo provider bodies, request URLs or credentials into the UI.
      if (!controller.signal.aborted) {
        const status = error instanceof ApiRequestError ? error.status : 0
        if (status === 409) setSongs([])
        setInfo(safeFailure[status] ?? '请求失败。请检查网络、平台和会员密钥，或导入本地歌词。')
      }
    } finally {
      if (generation.current === id) { setBusy(false); pending.current = null }
    }
  }
  const search = () => {
    if (!q.trim() || !online || busy) return
    setSongs([])
    void run(async signal => {
      const res = await v2Api.searchLyrics(q.trim(), source, artist.trim(), duration, signal)
      if (signal.aborted) return
      setSongs(res.songs)
      setInfo(res.songs.length ? '' : '没有匹配结果。可换个平台或去掉歌手再试。')
    })
  }
  const match = () => {
    if (!enableAutoMatch || !q.trim() || !online || busy) return
    setSearchOpen(true)
    setSongs([])
    void run(async signal => {
      const res = await v2Api.matchLyrics({
        title: q.trim(),
        artist: artist.trim() || undefined,
        duration: duration && Number.isFinite(duration) && duration > 0 ? duration : undefined,
        source,
      }, signal)
      if (signal.aborted) return
      setSongs(res.songs)
      if (res.status === 'matched' && res.selected && res.lyrics?.lrc_text?.trim()
          && res.lyrics.source === res.selected.source && res.lyrics.mid === res.selected.mid) {
        const candidate = res.selected
        setPreview({
          label: [allNames[candidate.source], candidate.title, candidate.singer, candidate.album, durationLabel(candidate.duration)].filter(Boolean).join(' · '),
          text: res.lyrics.lrc_text,
          evidence: candidate.match_reasons?.join(' · '),
          suggested: true,
        })
        setInfo('找到高匹配建议。请核对以下歌曲版本和歌词，再决定是否填入。')
      } else if (res.status === 'not_found') {
        setInfo('没有找到匹配曲目。请调整歌名或歌手，或导入本地歌词。')
      } else {
        setInfo('需要核对：歌手、时长、曲目版本或唯一性尚不足以确认。请从候选中手动选择。')
      }
    })
  }
  const getLrc = (song: { source: LyricFetchSource; mid: string; title: string; singer?: string }) => void run(async signal => {
    const res = await v2Api.fetchLyrics(song.mid, song.source, signal)
    if (signal.aborted) return
    if (!res.lrc_text?.trim()) { setInfo('这个版本没有可用歌词。'); return }
    setPreview({ label: [allNames[song.source], song.title, song.singer].filter(Boolean).join(' · '), text: res.lrc_text })
  })
  const importFile = async (file: File) => {
    resetLookup()
    if (!/\.(?:lrc|txt)$/i.test(file.name) || file.size > 1024 * 1024) {
      setInfo('请选择 1 MB 以内的 UTF-8 .lrc 或 .txt 文件。'); return
    }
    const id = generation.current
    try {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
      if (generation.current !== id) return
      if (!text.trim() || text.includes('\u0000')) { setInfo('文件为空或不是 UTF-8 文本。'); return }
      setPreview({ label: file.name, text, local: true })
    } catch { if (generation.current === id) setInfo('无法读取歌词。请将文件另存为 UTF-8 文本后重试。') }
  }
  return <section className="lyrics-lookup" aria-label="歌词来源">
    <div className="lyrics-actions">
      {enableAutoMatch && <button type="button" className="lyrics-auto" disabled={!online || busy || !q.trim()}
        onClick={match}>自动匹配歌词</button>}
      <button type="button" aria-expanded={searchOpen} aria-controls={panelId} onClick={() => {
        if (searchOpen) resetLookup()
        setSearchOpen(!searchOpen)
      }}>在线搜词</button>
      <button type="button" onClick={() => fileInput.current?.click()}>导入本地歌词</button>
      <input ref={fileInput} type="file" hidden accept=".lrc,.txt" aria-label="选择本地歌词文件"
        onChange={e => { const f = e.target.files?.[0]; e.target.value = ''; if (f) void importFile(f) }} />
    </div>
    {enableAutoMatch && !searchOpen && (
      <small>{isOffline ? '严格离线模式下仅可编辑或导入本地歌词。' :
        !settings?.has_yaohud_key ? '可在在线搜词中配置会员密钥。' :
        `匹配条件：${[q || '请输入歌名', artist, durationLabel(duration)].filter(Boolean).join(' · ')}。仅点击时联网。`}</small>
    )}
    {searchOpen && <div id={panelId} className="lyrics-search">
      {isOffline && <p role="status">严格离线：在线搜词已停用，仍可粘贴或导入本地歌词。</p>}
      {failed && <button type="button" onClick={retry}>重试读取搜词设置</button>}
      {settings && <KeyEditor configured={settings.has_yaohud_key} />}
      {!settings && !failed && <small>正在读取本机设置…</small>}
      {!isOffline && settings && !settings.has_yaohud_key && <small>先配置会员密钥，或使用本地歌词。</small>}
      <form className="lyrics-fields" onSubmit={e => { e.preventDefault(); search() }}>
        <input aria-label="歌名" maxLength={160} placeholder="歌名" value={q} onChange={e => { resetLookup(); setQ(e.target.value); onQueryChange?.(e.target.value, artist) }} />
        <input aria-label="歌手" maxLength={120} placeholder="歌手（可选）" value={artist} onChange={e => { resetLookup(); setArtist(e.target.value); onQueryChange?.(q, e.target.value) }} />
        <select aria-label="歌词平台" value={source} onChange={e => { resetLookup(); setSource(e.target.value as typeof source) }}>
          <option value="auto">自动</option>
          {Object.entries(sourceNames).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
        </select>
        <button type="submit" disabled={!online || !q.trim() || busy}>搜索</button>
      </form>
      <small>点击搜索{enableAutoMatch && '或自动匹配'}才会发送歌名、歌手{durationLabel(duration) ? `和时长（${durationLabel(duration)}）` : ''}，不会上传音频。</small>
      <details className="lyrics-key">
        <summary>按已知曲目 ID 查词</summary>
        <form className="lyrics-fields" onSubmit={e => {
          e.preventDefault()
          const mid = trackId.trim()
          if (online && !busy && /^[A-Za-z0-9_-]{1,128}$/.test(mid)) getLrc({ source: directSource, mid, title: mid })
        }}>
          <select aria-label="已知 ID 所属平台" value={directSource} onChange={e => { resetLookup(); setDirectSource(e.target.value as 'kg' | 'mg') }}>
            {Object.entries(directNames).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
          </select>
          <input aria-label="已知曲目 ID" placeholder="平台曲目 ID（不是分享链接）" maxLength={128}
            value={trackId} onChange={e => { resetLookup(); setTrackId(e.target.value) }} />
          <button type="submit" disabled={!online || busy || !/^[A-Za-z0-9_-]{1,128}$/.test(trackId.trim())}>按 ID 预览</button>
        </form>
      </details>
      {online && songs.length > 0 && <ul className="lyrics-results" aria-label="曲目候选">
        {songs.map(s => <li key={s.source + ':' + s.mid}>
          <div><strong>{s.title}</strong>
            <small>{[sourceNames[s.source], s.singer || '未知歌手', s.album, durationLabel(s.duration)].filter(Boolean).join(' · ')}</small>
            {!!s.match_reasons?.length && <small>{s.match_reasons.join(' · ')}</small>}
          </div>
          <button type="button" disabled={busy} onClick={() => getLrc(s)}>预览歌词</button>
        </li>)}
      </ul>}
    </div>}
    {busy && <small role="status">查询中…</small>}
    {info && <p role="status">{info}</p>}
    {preview && (preview.local || online) && <div className="lyrics-preview" aria-label="歌词预览">
      <strong>{preview.label}</strong>
      {preview.suggested && <small>高匹配建议，待本人确认。{preview.evidence}</small>}
      <pre tabIndex={0}>{preview.text}</pre>
      <div className="lyrics-actions">
        <button type="button" onClick={() => {
          onApply(preview.text)
          setPreview(null); setInfo('歌词已填入，可继续编辑。')
        }}>{currentText.trim() ? '替换现有歌词' : '使用这份歌词'}</button>
        <button type="button" onClick={() => setPreview(null)}>取消</button>
      </div>
    </div>}
  </section>
}
