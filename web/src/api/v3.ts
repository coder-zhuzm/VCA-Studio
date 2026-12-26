export type V3InputMode = 'auto' | 'dry_vocal' | 'full_song'

export type V3CoverStatus =
  | 'queued'
  | 'running'
  | 'ready_a'
  | 'needs_review'
  | 'needs_track_selection'
  | 'completed_direct_only'
  | 'completed'
  | 'failed'
  | 'cancelled'

export interface V3StageState {
  status: 'pending' | 'running' | 'succeeded' | 'failed' | 'skipped'
  label: string
  output_path?: string
  started_at?: string
  finished_at?: string
  error?: string
}

export interface V3DiagnosticItem {
  phrase_id: string
  start: number
  end: number
  lyrics: string
  issue_type: string
  reason: string
  severity: 'high' | 'medium' | 'low'
  suggested_action: string
  flagged: boolean
  candidate_ready?: boolean
  metrics?: Record<string, number | string | boolean>
}

export interface V3ExportVersion {
  version: number
  label: string
  path: string
  replaced_phrases: string[]
  created_at: string
}

export interface V3Preset {
  transpose_semitones: number
  index_rate: number
  protect: number
  rms_mix_rate: number
  filter_radius: number
  output_dir: string
}

/** Current workers key rows by phrase_id; older covers embed it in each row. */
export interface V3AutoAttempt {
  method?: string
  status?: 'submitted' | 'accepted' | 'rejected' | 'failed' | 'skipped'
  accepted?: boolean
  rejection_reason?: string
  elapsed_ms?: number
}

export type V3AutoAttemptHistory =
  | Record<string, V3AutoAttempt[]>
  | Array<V3AutoAttempt & { phrase_id: string }>

export interface V3LyricAlignment {
  status: 'aligned' | 'partial' | 'needs_review' | 'missing'
  source?: string
  level?: 'line' | 'word' | 'none'
  confidence?: 'high' | 'low' | 'none'
  reason?: string
  offset_sec?: number | null
  anchor_count?: number
  words?: Array<{ text: string; start: number; end: number }>
}
export interface V3ScorePhrase {
  id: string
  index?: number
  start: number
  end: number
  orig_lyrics?: string
  new_lyrics?: string
  lyrics_source?: string
  lyrics_language?: string
  lyrics_confirmed?: boolean | null
  pronunciation_verified?: boolean
  lyrics_revision?: number
  lyric_modified?: boolean
  last_bounded_edit?: unknown
  lyric_alignment?: V3LyricAlignment
  notes?: Array<{ id?: string; start: number; end: number; midi: number; char: string; pinyin?: string; type?: string }>
}
export interface V3Score {
  f0_reference?: { hop_sec: number; start_offset_sec?: number; hz: number[] }
  phrases?: V3ScorePhrase[]
  lyric_alignment?: V3LyricAlignment
}

export interface V3CoverRecord {
  id: string
  project_id: string
  client_request_id: string | null
  version: number
  title: string
  input_mode: V3InputMode
  detected_input_mode: string
  auto_refine: boolean
  model_id: string | null
  model_name?: string
  model_sample_rate?: number
  preset: V3Preset
  source_audio_path: string
  accompaniment_path: string
  lyrics_text: string
  status: V3CoverStatus
  current_stage: string
  progress: number
  stages: Record<string, V3StageState>
  artifacts: {
    effective_input_mode?: string
    lead_dry?: string
    instrumental?: string
    backing_harmonies?: string
    direct_vocal_a?: string
    active_export_path?: string
    export_versions?: V3ExportVersion[]
    candidate_manifest?: Record<
      string,
      {
        phrase_id: string
        action: string
        cache_key: string
        take_id?: string
        wav_path: string
        backend: string
        rvc_backend?: string
        start: number
        end: number
        lyrics_snapshot?: { orig_lyrics?: string; new_lyrics?: string }
        score_snapshot?: V3ScorePhrase
        audition?: { start: number; end: number }
        bounded_edit?: boolean
        effective_boundary?: {
          edit_start_sec: number
          edit_end_sec: number
          crossfade_ms?: number
          crossfade_included?: boolean
        }
      }
    >
    candidate_takes?: Record<
      string,
      Record<
        string,
        {
          take_id: string
          wav_path: string
          action: string
          rvc_backend?: string
          start: number
          end: number
          lyrics_snapshot?: { orig_lyrics?: string; new_lyrics?: string }
          score_snapshot?: V3ScorePhrase
          audition?: { start: number; end: number }
          bounded_edit?: boolean
          effective_boundary?: {
            edit_start_sec: number
            edit_end_sec: number
            crossfade_ms?: number
            crossfade_included?: boolean
          }
        }
      >
    >
    preview_takes?: Record<string, string>
    refine_skipped_reason?: string
    refine_skipped_reasons?: Record<string, string>
    auto_attempt_history?: V3AutoAttemptHistory
    [key: string]: unknown
  }
  diagnostics: V3DiagnosticItem[]
  decisions: {
    phrases?: Record<
      string,
      {
        choice: 'A' | 'B'
        take_id?: string | null
        action: string
        candidate_wav?: string
        content_digest?: string
        updated_at: string
      }
    >
    undo_stack?: Array<{ phrase_id: string; previous: unknown; ts: string }>
  }
  error: string
  error_detail?: {
    stage?: string
    model_filename?: string
    reason?: string
    recoverable?: boolean
    candidates?: Array<{ path: string; filename: string; raw_tag?: string; normalized_tag?: string }>
  }
  logs: Array<{ ts: string; level: string; message: string }>
  playable_a?: boolean
  playable_export?: boolean
  active_export_version?: number | null
  flagged_count?: number
  pending_review_count?: number
  review_buckets?: {
    needs_lyrics: string[]
    pending_listen: string[]
    kept_a: string[]
    adopted: string[]
  }
  review_bucket_counts?: {
    needs_lyrics: number
    pending_listen: number
    kept_a: number
    adopted: number
  }
  phrase_review_meta?: Record<
    string,
    {
      bucket: 'needs_lyrics' | 'pending_listen' | 'kept_a' | 'adopted'
      rejection_reason: string
      candidate_playable: boolean
      monitor_gain_b: number
      preview_take_id: string | null
      adopted_take_id: string | null
    }
  >
  score?: V3Score
  direct_score?: V3Score
  created_at: string
  updated_at: string
}

export interface V3DetectionResult {
  detected_mode: 'dry_vocal' | 'full_song'
  confidence: number
  reason: string
  duration_sec: number
  sample_rate: number
  channels: number
}

export interface V3UploadResponse {
  ok: boolean
  role: string
  path: string
  filename: string
  metadata?: { title?: string; artist?: string }
  detection?: V3DetectionResult | null
  peaks?: { peaks: number[]; duration_sec: number; sample_rate: number } | null
}

export type DownloadSource = 'auto' | 'cn' | 'direct'

export interface SeparationInstall {
  state: 'idle' | 'running' | 'paused' | 'done' | 'failed'
  phase?: 'probing' | 'connecting' | 'downloading' | 'verifying'
  source?: DownloadSource
  threads?: number
  model_id?: string
  active_source?: string
  workers?: number
  speed_bps?: number
  resumed?: number
  eta_seconds?: number
  pausing?: boolean
  index?: number
  total?: number
  filename?: string
  received?: number
  size?: number
  error?: string
}

export interface V3OfflineStatus {
  offline_mode: boolean
  models_cache_dir: string
  tiers: Record<string, { label: string; ready: boolean; missing: string[] }>
  resources: Array<{
    id: string
    tier: string
    name: string
    rel_path: string
    required: boolean
    present: boolean
    license: string
    commercial_ok: boolean
    note: string
  }>
  network_guards: {
    online_lyric_search_blocked: boolean
    cloud_dispatch_blocked: boolean
    implicit_hf_download_blocked: boolean
  }
}

export interface V3LibraryFileStatus {
  path: string
  status: 'ok' | 'missing' | 'changed'
  expected_digest: string
  actual_digest: string
}

export interface V3LibraryVersion {
  id: string
  song_id: string
  version: number
  source_audio_path: string
  lead_dry_path: string
  lead_raw_path: string
  backing_harmonies_path: string
  instrumental_path: string
  musical_key: string
  note: string
  overall_health?: 'ok' | 'missing' | 'changed'
  file_status?: Record<string, V3LibraryFileStatus>
  created_at: string
}

export interface V3LibraryVoiceRun {
  id: string
  song_id: string
  song_version: number
  model_id: string | null
  model_name: string
  cover_id: string
  output_path: string
  created_at: string
}

export interface V3LibrarySong {
  id: string
  title: string
  source_origin: string
  license_note: string
  musical_key: string
  active_version: number
  current_version: V3LibraryVersion | null
  versions: V3LibraryVersion[]
  voice_runs: V3LibraryVoiceRun[]
  created_at: string
  updated_at: string
}

export class V3ApiError extends Error {
  status: number
  readonly code?: string
  constructor(status: number, message: string, code?: string) {
    super(message)
    this.name = 'V3ApiError'
    this.status = status
    this.code = code
  }
}

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    let code: string | undefined
    try {
      const { detail } = await res.json()
      if (typeof detail?.message === 'string' && typeof detail?.code === 'string') {
        msg = detail.message
        code = detail.code
      } else if (detail) msg = String(detail)
    } catch {
      // ignore non-json error body
    }
    throw new V3ApiError(res.status, msg, code)
  }
  return (await res.json()) as T
}

export function uploadV3AudioWithProgress(
  file: File,
  role: 'source' | 'accompaniment' = 'source',
  onProgress?: (pct: number) => void,
): Promise<V3UploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/v3/covers/upload')
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100))
      }
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as V3UploadResponse)
        } catch (err) {
          reject(err)
        }
      } else {
        reject(new Error(xhr.responseText || `上传失败 (${xhr.status})`))
      }
    }
    xhr.onerror = () => reject(new Error('上传网络异常'))
    const fd = new FormData()
    fd.append('file', file)
    fd.append('role', role)
    xhr.send(fd)
  })
}

export const v3Api = {
  listCovers: (limit = 60) => reqJson<{ ok: boolean; covers: V3CoverRecord[] }>(`/api/v3/covers?limit=${limit}`),

  getCover: (coverId: string) => reqJson<{ ok: boolean; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}`),

  createCover: (body: {
    source_audio_path: string
    title?: string
    input_mode: V3InputMode
    auto_refine: boolean
    model_id?: string | null
    preset?: Partial<V3Preset>
    accompaniment_path?: string
    lyrics_text?: string
    client_request_id?: string
    save_model_preset?: boolean
  }) =>
    reqJson<{ ok: boolean; deduplicated: boolean; project_id: string; cover: V3CoverRecord }>('/api/v3/covers', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  cancelCover: (coverId: string) =>
    reqJson<{ ok: boolean; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/cancel`, { method: 'POST' }),

  retryCover: (coverId: string) =>
    reqJson<{ ok: boolean; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/retry`, { method: 'POST' }),

  selectTracks: (
    coverId: string,
    body: { stage: string; model_filename: string; mapping: Record<string, string>; remember_mapping: boolean },
  ) =>
    reqJson<{ ok: boolean; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/select_tracks`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  setDecision: (
    coverId: string,
    body: { phrase_id: string; choice: 'A' | 'B'; take_id?: string | null; expected_version?: number; action?: string },
  ) =>
    reqJson<{ ok: boolean; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/decisions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  undoDecision: (coverId: string, expected_version?: number) =>
    reqJson<{ ok: boolean; undone: boolean; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/undo`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expected_version }),
    }),

  resingPhrase: (
    coverId: string,
    body: {
      phrase_id: string
      action: string
      new_lyrics?: string
      edit_start?: number
      edit_end?: number
      expected_version?: number
    },
  ) =>
    reqJson<{ ok: boolean; take_id?: string; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/resing_phrase`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  exportCover: (
    coverId: string,
    body: {
      label?: string
      output_dir?: string
      rollback_version?: number
      expected_version?: number
      export_mode?: 'vocal_pcm' | 'master_mix'
      loudness_preset?: 'streaming' | 'hot'
    } = {},
  ) =>
    reqJson<{ ok: boolean; export: V3ExportVersion; cover: V3CoverRecord }>(`/api/v3/covers/${coverId}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  getPeaks: (coverId: string, slot = 'direct_a', bins = 220) =>
    reqJson<{ ok: boolean; peaks: number[]; duration_sec: number; sample_rate: number }>(
      `/api/v3/covers/${coverId}/peaks?slot=${encodeURIComponent(slot)}&bins=${bins}`,
    ),

  getModelPreset: (modelId: string) => reqJson<{ ok: boolean; preset: V3Preset }>(`/api/v3/models/${modelId}/preset`),

  saveModelPreset: (modelId: string, preset: Partial<V3Preset>) =>
    reqJson<{ ok: boolean; preset: V3Preset }>(`/api/v3/models/${modelId}/preset`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset }),
    }),

  separationInstall: () => reqJson<SeparationInstall>('/api/v3/separation_models'),

  installSeparation: (id: string, source: DownloadSource, threads: number) => {
    const params = new URLSearchParams({ model_id: id, source, threads: String(threads) })
    return reqJson<SeparationInstall>(`/api/v3/separation_models?${params}`, {
      method: 'POST',
      headers: { 'X-VCA-Install': '1' },
    })
  },

  pauseSeparation: () =>
    reqJson<SeparationInstall>('/api/v3/separation_models/pause', {
      method: 'POST',
      headers: { 'X-VCA-Install': '1' },
    }),

  getOfflineStatus: () => reqJson<{ ok: boolean } & V3OfflineStatus>('/api/v3/offline_status'),

  setOfflineMode: (enabled: boolean) =>
    reqJson<{ ok: boolean } & V3OfflineStatus>(`/api/v3/offline_mode?enabled=${enabled ? 'true' : 'false'}`, {
      method: 'PUT',
    }),

  reportPlaybackTrace: (
    coverId: string,
    body: {
      phrase_id: string
      loaded_take_id: string
      http_status?: number | null
      media_error?: string
      fallback_to_a: boolean
      fallback_reason?: string
    },
  ) =>
    reqJson<{ ok: boolean; trace: Record<string, unknown> }>(`/api/v3/covers/${coverId}/trace/playback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  alignLyrics: (coverId: string, body: { lyrics_text: string; expected_version: number }) =>
    reqJson<{ ok: boolean; cover: V3CoverRecord; filled_phrases: number; preserved_phrases: number }>(
      `/api/v3/covers/${coverId}/lyrics_align`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
  lyricsLrcUrl: (coverId: string) => `/api/v3/covers/${coverId}/lyrics_lrc`,

  preflightLyrics: (
    coverId: string,
    body: { phrase_id: string; new_lyrics: string; edit_start?: number; edit_end?: number },
  ) =>
    reqJson<{
      ok: boolean
      code?: string
      requested_chars: number
      current_slots: number
      max_capacity: number
      overflow_chars: number
      warning: string
      recommended_mode?: 'compare_f0_midi' | 'midi_priority'
      candidate_methods?: string[]
      effective_boundary?: {
        edit_start_sec: number
        edit_end_sec: number
        crossfade_ms: number
        crossfade_included: boolean
      }
      adjustable_range: {
        start: number
        end: number
        max_end: number
        current_duration: number
        min_required_duration: number
        recommended_max_chars: number
      }
      crosses_next_phrase: boolean
      lyrics_language: string
      unsupported_chars: string[]
    }>(`/api/v3/covers/${coverId}/lyrics_preflight`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  audioUrl: (coverId: string, slot: string, phraseId?: string, takeId?: string) => {
    const qs = new URLSearchParams()
    if (phraseId) qs.set('phrase_id', phraseId)
    if (takeId) qs.set('take_id', takeId)
    const query = qs.toString()
    return `/api/v3/covers/${coverId}/audio/${slot}${query ? `?${query}` : ''}`
  },

  downloadUrl: (coverId: string, version?: number) =>
    `/api/v3/covers/${coverId}/download${version != null ? `?version=${version}` : ''}`,

  listLibrary: (limit = 100) =>
    reqJson<{ ok: boolean; library_enabled: boolean; songs: V3LibrarySong[] }>(`/api/v3/library?limit=${limit}`),

  setLibraryEnabled: (enabled: boolean) =>
    reqJson<{ ok: boolean; library_enabled: boolean }>(`/api/v3/library/enabled?enabled=${enabled ? 'true' : 'false'}`, {
      method: 'PUT',
    }),

  saveLibraryFromCover: (
    coverId: string,
    body: { title?: string; license_note?: string; musical_key?: string; note?: string } = {},
  ) =>
    reqJson<{ ok: boolean; song: V3LibrarySong }>(`/api/v3/library/from_cover/${coverId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  createCoverFromLibrary: (
    songId: string,
    body: {
      model_id?: string | null
      preset?: Partial<V3Preset>
      auto_refine?: boolean
      version?: number
      allow_changed_files?: boolean
      title?: string
    } = {},
  ) =>
    reqJson<{ ok: boolean; voice_run: V3LibraryVoiceRun; cover: V3CoverRecord }>(`/api/v3/library/${songId}/create_cover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  relocateLibrary: (
    songId: string,
    body: { files: Record<string, string>; allow_modified?: boolean; note?: string },
  ) =>
    reqJson<{ ok: boolean; relocation: Record<string, string>; song: V3LibrarySong }>(`/api/v3/library/${songId}/relocate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  rollbackLibrary: (songId: string, version: number) =>
    reqJson<{ ok: boolean; song: V3LibrarySong }>(`/api/v3/library/${songId}/rollback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version }),
    }),
}

export function subscribeV3Covers(
  onSnapshot: (covers: V3CoverRecord[]) => void,
  onUpdate: (cover: V3CoverRecord) => void,
): () => void {
  let ws: WebSocket | null = null
  let closed = false
  let timer: number | undefined

  const connect = () => {
    if (closed) return
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    ws = new WebSocket(`${proto}//${window.location.host}/ws/v3/covers`)
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data)
        if (data?.type === 'v3_snapshot' && Array.isArray(data.covers)) {
          onSnapshot(data.covers as V3CoverRecord[])
        } else if (data?.type === 'v3_cover_update' && data.cover) {
          onUpdate(data.cover as V3CoverRecord)
        }
      } catch {
        // ignore malformed ws message
      }
    }
    ws.onclose = () => {
      if (!closed) {
        timer = window.setTimeout(connect, 2000)
      }
    }
    ws.onerror = () => {
      ws?.close()
    }
  }

  connect()
  return () => {
    closed = true
    if (timer !== undefined) window.clearTimeout(timer)
    ws?.close()
  }
}
