/**
 * VCA-Studio V2 FastAPI REST + WebSocket + HTTP Range Audio client.
 * Completely replaces legacy pywebview Base64 audio bridging (Red Line #3).
 */

export interface ComputeNode {
  id: string
  name: string
  node_type: 'local' | 'autodl_ssh' | 'colab_drive'
  config: Record<string, unknown>
  status: string
  is_active: boolean
  created_at: string
  updated_at: string
}

export interface DatasetFile {
  filename: string
  tag: 'song_low' | 'song_mid' | 'song_high' | 'speech'
  path: string
  size_bytes: number
}

export interface DatasetRecord {
  id: string
  name: string
  status: string
  files: DatasetFile[]
  qc_report: Record<string, unknown>
  output_dir: string
  total_song_sec: number
  total_speech_sec: number
  speech_ratio: number
  created_at: string
  updated_at: string
}

export interface ModelRecord {
  id: string
  name: string
  framework: string
  sample_rate: number
  checkpoint_path: string
  index_path: string
  profile: {
    midi_percentiles?: Record<string, number>
    hz_percentiles?: Record<string, number>
    voiced_frames?: number
  }
  dataset_id?: string | null
  status: string
  is_default: boolean
  created_at: string
  updated_at: string
}

export interface ScoreNote {
  id: string
  start: number
  end: number
  midi: number
  char: string
  pinyin: string
  type: 'lyric' | 'slur' | 'rest'
}

export interface ScorePhrase {
  id: string
  index: number
  start: number
  end: number
  orig_lyrics: string
  new_lyrics: string
  dirty: boolean
  rendered_wav: string
  notes: ScoreNote[]
}

export interface VocalScore {
  version: number
  bpm: number
  detected_key: {
    root: string
    mode: string
    scale_pitch_classes: number[]
  }
  transpose_vocal_semitones: number
  transpose_inst_semitones: number
  f0_reference?: {
    hop_sec: number
    hz: number[]
  }
  phrases: ScorePhrase[]
}

export interface ProjectRecord {
  id: string
  name: string
  source_audio_path: string
  model_id?: string | null
  status: string
  stems: Record<string, string>
  score: VocalScore | Record<string, never>
  mix_params: Record<string, unknown>
  output_path: string
  project_dir: string
  created_at: string
  updated_at: string
}

export interface JobRecord {
  id: string
  project_id?: string | null
  dataset_id?: string | null
  model_id?: string | null
  job_type: string
  node_id?: string | null
  status: 'pending' | 'running' | 'succeeded' | 'failed' | 'cancelled'
  stage: string
  progress: number
  result: Record<string, unknown>
  error: string
  logs: Array<{ ts: string; level: string; message: string }>
  created_at: string
  updated_at: string
}

export interface PitchAdvice {
  transpose_vocal_semitones: number
  transpose_inst_semitones: number
  is_cross_gender: boolean
  comfort_score: number
  reason: string
}

export interface DaoziWarning {
  note_id: string
  char_index: number
  char: string
  reason: string
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? ''

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = (await res.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return (await res.json()) as T
}

export function getAudioStreamUrl(filePath: string, cacheBust?: string | number): string {
  const params = new URLSearchParams({ path: filePath })
  if (cacheBust !== undefined) params.set('v', String(cacheBust))
  return `${API_BASE}/api/audio/stream?${params.toString()}`
}

export function getProjectAudioUrl(projectId: string, kind: string, cacheBust?: string | number): string {
  const q = cacheBust !== undefined ? `?v=${encodeURIComponent(String(cacheBust))}` : ''
  return `${API_BASE}/api/projects/${encodeURIComponent(projectId)}/audio/${encodeURIComponent(kind)}${q}`
}

export function subscribeJobs(onUpdate: (job: JobRecord) => void, jobId?: string): () => void {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = API_BASE ? API_BASE.replace(/^https?:/, proto) : `${proto}//${window.location.host}`
  const url = jobId ? `${host}/ws/jobs/${encodeURIComponent(jobId)}` : `${host}/ws/jobs`
  const ws = new WebSocket(url)
  ws.onmessage = (evt) => {
    try {
      const data = JSON.parse(String(evt.data)) as { type?: string; job?: JobRecord }
      if (data.type === 'job_update' && data.job) {
        onUpdate(data.job)
      }
    } catch {
      // ignore malformed frames
    }
  }
  return () => {
    try {
      ws.close()
    } catch {
      // ignore close errors
    }
  }
}

export const v2Api = {
  health: () => request<{ ok: boolean; version: string; db_journal_mode: string; active_node: ComputeNode }>('/api/health'),

  // Compute Nodes
  listNodes: () => request<{ ok: boolean; nodes: ComputeNode[] }>('/api/nodes'),
  upsertNode: (payload: {
    id?: string
    name: string
    node_type: 'local' | 'autodl_ssh' | 'colab_drive'
    config: Record<string, unknown>
    is_active?: boolean
  }) =>
    request<{ ok: boolean; node: ComputeNode }>('/api/nodes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  activateNode: (nodeId: string) =>
    request<{ ok: boolean; node: ComputeNode }>(`/api/nodes/${encodeURIComponent(nodeId)}/activate`, {
      method: 'POST',
    }),
  deleteNode: (nodeId: string) =>
    request<{ ok: boolean }>(`/api/nodes/${encodeURIComponent(nodeId)}`, { method: 'DELETE' }),
  checkNodeHealth: (nodeId: string) =>
    request<Record<string, unknown>>(`/api/nodes/${encodeURIComponent(nodeId)}/health`),

  // Datasets & Training
  listDatasets: () => request<{ ok: boolean; datasets: DatasetRecord[] }>('/api/datasets'),
  createDataset: (name: string) =>
    request<{ ok: boolean; dataset: DatasetRecord }>('/api/datasets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    }),
  uploadDatasetFile: (datasetId: string, tag: DatasetFile['tag'], file: File) => {
    const fd = new FormData()
    fd.append('tag', tag)
    fd.append('file', file)
    return request<{ ok: boolean; dataset: DatasetRecord }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/upload`,
      { method: 'POST', body: fd },
    )
  },
  runDatasetQC: (datasetId: string, unlockSpeechCap = false) =>
    request<{ ok: boolean; job: JobRecord }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/qc?unlock_speech_cap=${unlockSpeechCap}`,
      { method: 'POST' },
    ),
  trainDataset: (
    datasetId: string,
    payload: { model_name: string; epochs: number; sample_rate: number; batch_size?: number },
  ) =>
    request<{ ok: boolean; model: ModelRecord; job: JobRecord }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/train`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
    ),

  // Models
  listModels: () => request<{ ok: boolean; models: ModelRecord[] }>('/api/models'),
  setDefaultModel: (modelId: string) =>
    request<{ ok: boolean; model: ModelRecord }>(`/api/models/${encodeURIComponent(modelId)}/default`, {
      method: 'POST',
    }),

  // Projects & Workbench
  listProjects: () => request<{ ok: boolean; projects: ProjectRecord[] }>('/api/projects'),
  createProject: (name: string, modelId?: string) =>
    request<{ ok: boolean; project: ProjectRecord }>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, model_id: modelId || null }),
    }),
  getProject: (projectId: string) =>
    request<{ ok: boolean; project: ProjectRecord }>(`/api/projects/${encodeURIComponent(projectId)}`),
  uploadProjectSource: (projectId: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<{ ok: boolean; project: ProjectRecord }>(
      `/api/projects/${encodeURIComponent(projectId)}/upload_source`,
      { method: 'POST', body: fd },
    )
  },
  separateProject: (projectId: string) =>
    request<{ ok: boolean; job: JobRecord }>(`/api/projects/${encodeURIComponent(projectId)}/separate`, {
      method: 'POST',
    }),
  transcribeProject: (projectId: string, lyricsText = '') =>
    request<{ ok: boolean; job: JobRecord }>(
      `/api/projects/${encodeURIComponent(projectId)}/transcribe?lyrics_text=${encodeURIComponent(lyricsText)}`,
      { method: 'POST' },
    ),
  getPitchAdvice: (projectId: string, modelId?: string) =>
    request<{ ok: boolean; advice: PitchAdvice }>(
      `/api/projects/${encodeURIComponent(projectId)}/pitch_advice${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''}`,
    ),
  saveScore: (projectId: string, score: VocalScore) =>
    request<{ ok: boolean; score: VocalScore }>(`/api/projects/${encodeURIComponent(projectId)}/score`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(score),
    }),
  reflowPhrase: (projectId: string, phraseId: string, newLyrics: string) =>
    request<{ ok: boolean; score: VocalScore; warnings: DaoziWarning[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/score/reflow`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ phrase_id: phraseId, new_lyrics: newLyrics }),
      },
    ),
  exportMidiUrl: (projectId: string) => `${API_BASE}/api/projects/${encodeURIComponent(projectId)}/download_midi`,
  importMidi: (projectId: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<{ ok: boolean; score: VocalScore }>(
      `/api/projects/${encodeURIComponent(projectId)}/import_midi`,
      { method: 'POST', body: fd },
    )
  },
  importAceVocal: (projectId: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<{ ok: boolean; project: ProjectRecord; ace_guide_vocal: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/import_ace_vocal`,
      { method: 'POST', body: fd },
    )
  },
  renderPhrases: (projectId: string, phraseIds?: string[], modelId?: string) =>
    request<{ ok: boolean; job: JobRecord }>(`/api/projects/${encodeURIComponent(projectId)}/render_phrases`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ phrase_ids: phraseIds ?? null, model_id: modelId ?? null }),
    }),
  autoMix: (projectId: string, loudnessPreset: 'hot' | 'streaming' = 'streaming', harmonyMode = 'auto') =>
    request<{ ok: boolean; job: JobRecord }>(`/api/projects/${encodeURIComponent(projectId)}/auto_mix`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ loudness_preset: loudnessPreset, harmony_mode: harmonyMode }),
    }),

  // Jobs
  listJobs: (limit = 30) => request<{ ok: boolean; jobs: JobRecord[] }>(`/api/jobs?limit=${limit}`),
  cancelJob: (jobId: string) =>
    request<{ ok: boolean; job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    }),
}
